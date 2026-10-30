#include "rsb/pipeline.hpp"
#include "rsb/detection_rule.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <stdexcept>
namespace rsb {
namespace {
long long host_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void ck(cudaError_t s) { if(s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
template<class T, bool Host=false> struct Memory {
    T* p=nullptr;
    void allocate(size_t n) {
        if constexpr(Host) ck(cudaMallocHost(reinterpret_cast<void**>(&p), n*sizeof(T)));
        else ck(cudaMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)));
    }
    ~Memory() { if(p) { if constexpr(Host) cudaFreeHost(p); else cudaFree(p); } }
};
struct Stream {
    cudaStream_t s=nullptr;
    Stream() { ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { if(s) { cudaStreamSynchronize(s); cudaStreamDestroy(s); } }
};
struct Event {
    cudaEvent_t e=nullptr;
    Event() { ck(cudaEventCreate(&e)); }
    ~Event() { if(e) cudaEventDestroy(e); }
};
template<bool Tiled> __global__ void stencil(const uint16_t* p, uint32_t* sums, uint8_t* flags,
                        int h,int w,int g,int r,uint64_t a,int pad) {
    extern __shared__ uint32_t tile[];
    int tx=threadIdx.x, ty=threadIdx.y, x=blockIdx.x*blockDim.x+tx, y=blockIdx.y*blockDim.y+ty;
    int tw=blockDim.x+2*r, th=blockDim.y+2*r, pitch=tw+pad;
    if constexpr(Tiled) {
        for(int j=ty*blockDim.x+tx; j<tw*th; j+=blockDim.x*blockDim.y) {
            int yy=blockIdx.y*blockDim.y+j/tw-r, xx=blockIdx.x*blockDim.x+j%tw-r;
            tile[(j/tw)*pitch+j%tw]=(yy>=0&&yy<h&&xx>=0&&xx<w)?p[yy*w+xx]:0;
        }
        __syncthreads();
    }
    if(x>=w||y>=h) return;
    int i=y*w+x; uint32_t sum=0;
    bool valid=x>=r&&x<w-r&&y>=r&&y<h-r;
    if(valid) for(int dy=-r;dy<=r;++dy) for(int dx=-r;dx<=r;++dx)
        if(dy < -g || dy > g || dx < -g || dx > g)
            sum+=Tiled?tile[(ty+r+dy)*pitch+tx+r+dx]:p[(y+dy)*w+x+dx];
    if(sums) sums[i]=sum;
    flags[i]=valid&&detect_quantized(p[i],sum,a);
}
// Each block scans one padded row, at most 1024 elements; Blelloch exclusive + input.
template<class T> __global__ void rows(const T* in,uint64_t* out,int length,int padded) {
    __shared__ uint64_t v[1024];
    int row=blockIdx.x, t=threadIdx.x;
    for(int i=t;i<padded;i+=blockDim.x) v[i]=i<length?in[row*length+i]:0;
    __syncthreads();
    for(int d=1;d<padded;d*=2) {
        int i=(t+1)*2*d-1;
        if(i<padded) v[i]+=v[i-d];
        __syncthreads();
    }
    if(t==0) v[padded-1]=0;
    __syncthreads();
    for(int d=padded/2;d>=1;d/=2) {
        int i=(t+1)*2*d-1;
        if(i<padded) { uint64_t z=v[i-d]; v[i-d]=v[i]; v[i]+=z; }
        __syncthreads();
    }
    for(int i=t;i<length;i+=blockDim.x) out[row*length+i]=v[i]+in[row*length+i];
}
__global__ void transpose(const uint64_t* in,uint64_t* out,int h,int w,int pad) {
    extern __shared__ uint64_t tile64[];
    int x=blockIdx.x*32+threadIdx.x, y=blockIdx.y*32+threadIdx.y, pitch=32+pad;
    for(int j=0;j<32;j+=8) if(x<w&&y+j<h) tile64[(threadIdx.y+j)*pitch+threadIdx.x]=in[(y+j)*w+x];
    __syncthreads();
    x=blockIdx.y*32+threadIdx.x; y=blockIdx.x*32+threadIdx.y;
    for(int j=0;j<32;j+=8) if(x<h&&y+j<w) out[(y+j)*h+x]=tile64[threadIdx.x*pitch+threadIdx.y+j];
}
__device__ uint64_t at(const uint64_t* s,int h,int y,int x) { return (x<0||y<0)?0:s[x*h+y]; }
__device__ uint64_t box(const uint64_t* s,int h,int y,int x,int r) {
    return (at(s,h,y+r,x+r)-at(s,h,y-r-1,x+r))-(at(s,h,y+r,x-r-1)-at(s,h,y-r-1,x-r-1));
}
__global__ void query(const uint16_t* p,const uint64_t* s,uint32_t* sums,uint8_t* flags,
                      int h,int w,int g,int r,uint64_t a) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*w) return;
    int y=i/w,x=i%w; bool valid=y>=r&&y<h-r&&x>=r&&x<w-r;
    uint32_t sum=valid?uint32_t(box(s,h,y,x,r)-box(s,h,y,x,g)):0;
    if(sums) sums[i]=sum;
    flags[i]=valid&&detect_quantized(p[i],sum,a);
}
__global__ void widen(const uint8_t* f,uint32_t* v,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) v[i]=f[i];
}
// Hierarchical stable exclusive scan: 1024-element blocks, a single top scan
// (at most 1024 blocks), then uniform add. All additions fit uint32 for flags.
__global__ void scan_blocks(const uint32_t* in,uint32_t* out,uint32_t* totals,int n) {
    __shared__ uint32_t tree[1024];int t=threadIdx.x,base=blockIdx.x*1024;
    for(int j=t;j<1024;j+=512) tree[j]=base+j<n?in[base+j]:0;
    __syncthreads();
    for(int d=1;d<1024;d*=2) {int j=(t+1)*2*d-1;if(j<1024) tree[j]+=tree[j-d];__syncthreads();}
    if(t==0) {if(totals) totals[blockIdx.x]=tree[1023];tree[1023]=0;}
    __syncthreads();
    for(int d=512;d>=1;d/=2) {
        int j=(t+1)*2*d-1;if(j<1024) {uint32_t temp=tree[j-d];tree[j-d]=tree[j];tree[j]+=temp;}
        __syncthreads();
    }
    for(int j=t;j<1024;j+=512) if(base+j<n) out[base+j]=tree[j];
}
__global__ void add_offsets(uint32_t* out,const uint32_t* blocks,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n) out[i]+=blocks[i/1024];
}
void exclusive_scan(const uint32_t* in,uint32_t* out,uint32_t* totals,uint32_t* offsets,int n,cudaStream_t stream) {
    int blocks=(n+1023)/1024;
    scan_blocks<<<blocks,512,0,stream>>>(in,out,totals,n);
    if(blocks>1) {
        scan_blocks<<<1,512,0,stream>>>(totals,offsets,nullptr,blocks);
        add_offsets<<<(n+255)/256,256,0,stream>>>(out,offsets,n);
    }
    ck(cudaGetLastError());
}
__global__ void scatter(const uint8_t* f,const uint32_t* offsets,uint32_t* list,uint32_t* count,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n&&f[i]) list[offsets[i]]=i;
    if(i==n-1) *count=offsets[i]+f[i];
}
int padded(int n) { int p=1; while(p<n) p*=2; return p; }
bool ready(cudaEvent_t e) { auto s=cudaEventQuery(e); if(s==cudaErrorNotReady) return false; ck(s); return true; }
}
struct Pipeline::Impl {
    HostTimes host;
    Config c; PipelineOptions o; size_t n; int state=0; bool flags_prepared=false;
    void return_output();
    Memory<uint16_t> input; Memory<uint16_t,true> host_input;
    Memory<uint8_t> flags; Memory<uint8_t,true> host_flags;
    Memory<uint32_t> sums,values,offsets,list,count,block_totals,block_offsets;
    Memory<uint32_t,true> host_sums,host_list,host_count;
    Memory<uint64_t> row,trans,sat;
    Event start,uploaded,detected,compacted,count_done,list_started,finished;
    cudaEvent_t epoch=nullptr;
    Stream stream; // destroyed first, before storage/events
    Impl(Config config,PipelineOptions options):c(config),o(options),n(size_t(c.height)*c.width) {
        c.validate();
        if(o.block_x<1||o.block_y<1||o.block_x>1024||o.block_y>1024||o.block_x*o.block_y>1024||o.padding<0||o.padding>1)
            throw std::invalid_argument("Invalid block or padding");
        input.allocate(n); host_input.allocate(n); flags.allocate(n); host_flags.allocate(n);
        host_list.allocate(n); host_count.allocate(1);
        if(o.diagnostic) { sums.allocate(n); host_sums.allocate(n); }
        if(o.algorithm==Algorithm::shared) {
            int limit=0,dev=0; ck(cudaGetDevice(&dev)); ck(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlock,dev));
            if(4*(o.block_x+2*c.radius()+o.padding)*(o.block_y+2*c.radius())>limit)
                throw std::invalid_argument("Shared tile exceeds device limit");
        }
        if(o.algorithm==Algorithm::sat64) { row.allocate(n); trans.allocate(n); sat.allocate(n); }
        if(o.output==Output::compact) {
            values.allocate(n); offsets.allocate(n); list.allocate(n); count.allocate(1);
            block_totals.allocate((n+1023)/1024);block_offsets.allocate((n+1023)/1024);
        }
    }
};
Pipeline::Pipeline(Config c,PipelineOptions o):impl(new Impl(c,o)) {}
Pipeline::~Pipeline()=default;
void Pipeline::submit(const std::vector<uint16_t>& p) {
    auto& v=*impl; if(v.state) throw std::logic_error("Slot still owned by previous frame");
    if(p.size()!=v.n) throw std::invalid_argument("Input size mismatch");
    v.flags_prepared=false;
    v.state=1; // poison slot on launch failure; never silently reuse pending work
    v.host={};
    std::memcpy(v.host_input.p,p.data(),v.n*2);
    v.host.pack_done_ns=host_now();
    auto s=v.stream.s; auto c=v.c; auto o=v.o;
    if(v.epoch) ck(cudaStreamWaitEvent(s,v.epoch));
    v.host.submit_ns=host_now();
    ck(cudaEventRecord(v.start.e,s));
    ck(cudaMemcpyAsync(v.input.p,v.host_input.p,v.n*2,cudaMemcpyHostToDevice,s));
    ck(cudaEventRecord(v.uploaded.e,s));
    if(o.algorithm==Algorithm::sat64) {
        rows<<<c.height,512,0,s>>>(v.input.p,v.row.p,c.width,padded(c.width));
        transpose<<<dim3((c.width+31)/32,(c.height+31)/32),dim3(32,8),32*(32+o.padding)*8,s>>>(v.row.p,v.trans.p,c.height,c.width,o.padding);
        rows<<<c.width,512,0,s>>>(v.trans.p,v.sat.p,c.height,padded(c.height));
        query<<<(v.n+255)/256,256,0,s>>>(v.input.p,v.sat.p,v.sums.p,v.flags.p,c.height,c.width,c.guard,c.radius(),c.coefficient);
    } else {
        bool shared=o.algorithm==Algorithm::shared;
        size_t bytes=shared?4*(o.block_x+2*c.radius()+o.padding)*(o.block_y+2*c.radius()):0;
        dim3 grid((c.width+o.block_x-1)/o.block_x,(c.height+o.block_y-1)/o.block_y),block(o.block_x,o.block_y);
        if(shared) stencil<true><<<grid,block,bytes,s>>>(v.input.p,v.sums.p,v.flags.p,c.height,c.width,c.guard,c.radius(),c.coefficient,o.padding);
        else stencil<false><<<grid,block,0,s>>>(v.input.p,v.sums.p,v.flags.p,c.height,c.width,c.guard,c.radius(),c.coefficient,o.padding);
    }
    ck(cudaGetLastError()); ck(cudaEventRecord(v.detected.e,s));
    v.return_output();
}
void Pipeline::Impl::return_output() {
    auto& v=*this; auto s=v.stream.s;
    if(v.o.output==Output::compact) {
        widen<<<(v.n+255)/256,256,0,s>>>(v.flags.p,v.values.p,v.n);
        exclusive_scan(v.values.p,v.offsets.p,v.block_totals.p,v.block_offsets.p,v.n,s);
        scatter<<<(v.n+255)/256,256,0,s>>>(v.flags.p,v.offsets.p,v.list.p,v.count.p,v.n);
        ck(cudaGetLastError());
        ck(cudaEventRecord(v.compacted.e,s));
        ck(cudaMemcpyAsync(v.host_count.p,v.count.p,4,cudaMemcpyDeviceToHost,s));
        ck(cudaEventRecord(v.count_done.e,s));
    } else {
        ck(cudaMemcpyAsync(v.host_flags.p,v.flags.p,v.n,cudaMemcpyDeviceToHost,s));
        ck(cudaEventRecord(v.finished.e,s)); v.state=2;
    }
}
void Pipeline::prepare_flags(const std::vector<uint8_t>& flags) {
    auto& v=*impl;
    if(v.state) throw std::logic_error("Slot is still owned");
    if(v.o.diagnostic) throw std::logic_error("Artificial flags have no diagnostic sums");
    if(flags.size()!=v.n || std::any_of(flags.begin(),flags.end(),[](uint8_t x){return x>1;}))
        throw std::invalid_argument("Invalid artificial flags");
    std::memcpy(v.host_flags.p,flags.data(),v.n);
    ck(cudaMemcpyAsync(v.flags.p,v.host_flags.p,v.n,cudaMemcpyHostToDevice,v.stream.s));
    ck(cudaStreamSynchronize(v.stream.s)); v.flags_prepared=true;
}
void Pipeline::submit_return() {
    auto& v=*impl;
    if(v.state || !v.flags_prepared) throw std::logic_error("Prepare flags on an idle slot first");
    v.state=1;
    ck(cudaEventRecord(v.start.e,v.stream.s));
    ck(cudaEventRecord(v.uploaded.e,v.stream.s));
    ck(cudaEventRecord(v.detected.e,v.stream.s));
    v.return_output();
}

bool Pipeline::poll() {
    auto& v=*impl;
    if(!v.state) throw std::logic_error("No submitted frame");
    if(v.state==1) {
        if(!ready(v.count_done.e)) return false;
        v.host.count_observed_ns=host_now();
        if(*v.host_count.p>v.n) throw std::runtime_error("Invalid compact count");
        ck(cudaEventRecord(v.list_started.e,v.stream.s));
        if(*v.host_count.p) ck(cudaMemcpyAsync(v.host_list.p,v.list.p,*v.host_count.p*4,cudaMemcpyDeviceToHost,v.stream.s));
        ck(cudaEventRecord(v.finished.e,v.stream.s)); v.state=2;
    }
    return ready(v.finished.e);
}
Detection Pipeline::take() {
    auto& v=*impl; if(!poll()) throw std::logic_error("Frame is not Host ready");
    Detection out;
    if(v.o.output==Output::compact) out.indices.assign(v.host_list.p,v.host_list.p+*v.host_count.p);
    else { for(uint32_t i=0;i<v.n;++i) if(v.host_flags.p[i]) out.indices.push_back(i); }
    if(v.o.diagnostic) {
        ck(cudaMemcpyAsync(v.host_sums.p,v.sums.p,v.n*4,cudaMemcpyDeviceToHost,v.stream.s));
        ck(cudaMemcpyAsync(v.host_flags.p,v.flags.p,v.n,cudaMemcpyDeviceToHost,v.stream.s));
        ck(cudaStreamSynchronize(v.stream.s));
        out.sums.assign(v.host_sums.p,v.host_sums.p+v.n);
        out.flags.assign(v.host_flags.p,v.host_flags.p+v.n);
    }
    v.state=0; return out;
}
HostTimes Pipeline::host_times() const { return impl->host; }
StageTimes Pipeline::times() const {
    auto& v=*impl; StageTimes t;
    ck(cudaEventElapsedTime(&t.h2d_ms,v.start.e,v.uploaded.e));
    ck(cudaEventElapsedTime(&t.detection_ms,v.uploaded.e,v.detected.e));
    ck(cudaEventElapsedTime(&t.return_ms,v.detected.e,v.finished.e));
    if(v.o.output==Output::compact) {
        ck(cudaEventElapsedTime(&t.compact_ms,v.detected.e,v.compacted.e));
        ck(cudaEventElapsedTime(&t.count_d2h_ms,v.compacted.e,v.count_done.e));
        ck(cudaEventElapsedTime(&t.list_d2h_ms,v.list_started.e,v.finished.e));
    }
    if(v.epoch) {
        ck(cudaEventElapsedTime(&t.gpu_start_ms,v.epoch,v.start.e));
        ck(cudaEventElapsedTime(&t.gpu_uploaded_ms,v.epoch,v.uploaded.e));
        ck(cudaEventElapsedTime(&t.gpu_detected_ms,v.epoch,v.detected.e));
        ck(cudaEventElapsedTime(&t.gpu_finished_ms,v.epoch,v.finished.e));
    }
    return t;
}
struct GpuClock::Impl {Event epoch;Impl(){ck(cudaEventRecord(epoch.e));ck(cudaEventSynchronize(epoch.e));}};
GpuClock::GpuClock():impl(new Impl) {}
GpuClock::~GpuClock()=default;
void Pipeline::set_timeline_origin(const GpuClock& clock) {
    if(impl->state) throw std::logic_error("Cannot change clock on an owned slot");
    impl->epoch=clock.impl->epoch.e;
}
Resources Pipeline::resources() const {
    auto& v=*impl;Resources r;cudaFuncAttributes attr{};
    int threads=v.o.block_x*v.o.block_y;
    r.dynamic_shared_bytes=v.o.algorithm==Algorithm::shared?4*(v.o.block_x+2*v.c.radius()+v.o.padding)*(v.o.block_y+2*v.c.radius()):0;
    if(v.o.algorithm==Algorithm::sat64) {
        ck(cudaFuncGetAttributes(&attr,query));
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.active_blocks_per_sm,query,256,0));
    } else {
        if(v.o.algorithm==Algorithm::shared) {
            ck(cudaFuncGetAttributes(&attr,stencil<true>));
            ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.active_blocks_per_sm,stencil<true>,threads,r.dynamic_shared_bytes));
        } else {
            ck(cudaFuncGetAttributes(&attr,stencil<false>));
            ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.active_blocks_per_sm,stencil<false>,threads,0));
        }
    }
    r.registers=attr.numRegs;r.static_shared_bytes=attr.sharedSizeBytes;
    r.device_bytes=3*v.n+(v.o.diagnostic?4*v.n:0)+(v.o.algorithm==Algorithm::sat64?24*v.n:0);
    if(v.o.output==Output::compact) r.device_bytes+=12*v.n+4+8*((v.n+1023)/1024);
    r.pinned_bytes=7*v.n+4+(v.o.diagnostic?4*v.n:0);
    return r;
}
Detection cuda_detect(const std::vector<uint16_t>& p,const Config& c,PipelineOptions o) {
    o.diagnostic=true; Pipeline v(c,o); v.submit(p); while(!v.poll()) {} return v.take();
}
void cuda_validate_primitives() {
    Stream stream;
    for(int n:{255,256,257,1023,1024,1025,1048576}) {
        Memory<uint32_t> input,output; input.allocate(n);output.allocate(n);
        std::vector<uint32_t> values(n),actual(n);for(int i=0;i<n;++i) values[i]=(i%7)==0;
        ck(cudaMemcpyAsync(input.p,values.data(),n*4,cudaMemcpyHostToDevice,stream.s));
        Memory<uint32_t> totals,offsets;totals.allocate((n+1023)/1024);offsets.allocate((n+1023)/1024);
        exclusive_scan(input.p,output.p,totals.p,offsets.p,n,stream.s);
        ck(cudaMemcpyAsync(actual.data(),output.p,n*4,cudaMemcpyDeviceToHost,stream.s));
        ck(cudaStreamSynchronize(stream.s));
        uint32_t sum=0;for(int i=0;i<n;++i) {
            if(actual[i]!=sum) throw std::runtime_error("Exclusive prefix mismatch");sum+=values[i];
        }
    }
    for(auto dims:{std::pair<int,int>{65,97},{257,259},{1024,1024}}) {
        int h=dims.first,w=dims.second,n=h*w;
        Memory<uint16_t> input;Memory<uint64_t> row,trans,sat;
        input.allocate(n);row.allocate(n);trans.allocate(n);sat.allocate(n);
        std::vector<uint16_t> p(n);std::vector<uint64_t> expected(n),actual(n);
        for(int i=0;i<n;++i) p[i]=h==1024?65535:uint16_t((i*17)%65536);
        for(int y=0;y<h;++y) {uint64_t running=0;for(int x=0;x<w;++x) {
            running+=p[y*w+x];expected[y*w+x]=running+(y?expected[(y-1)*w+x]:0);
        }}
        ck(cudaMemcpyAsync(input.p,p.data(),n*2,cudaMemcpyHostToDevice,stream.s));
        for(int pad:{0,1}) {
            rows<<<h,512,0,stream.s>>>(input.p,row.p,w,padded(w));
            transpose<<<dim3((w+31)/32,(h+31)/32),dim3(32,8),32*(32+pad)*8,stream.s>>>(row.p,trans.p,h,w,pad);
            rows<<<w,512,0,stream.s>>>(trans.p,sat.p,h,padded(h));
            ck(cudaGetLastError());
            ck(cudaMemcpyAsync(actual.data(),sat.p,n*8,cudaMemcpyDeviceToHost,stream.s));ck(cudaStreamSynchronize(stream.s));
            for(int y=0;y<h;++y) for(int x=0;x<w;++x)
                if(actual[x*h+y]!=expected[y*w+x]) throw std::runtime_error("Transposed SAT coordinate mismatch");
        }
    }
}

}
