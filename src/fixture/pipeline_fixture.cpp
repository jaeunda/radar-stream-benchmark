// CPU stand-in for the CUDA Pipeline, used only to rehearse orchestration without a GPU.
// Service times are fixed constants, not measurements. Every record produced through
// this backend identifies itself as cpu_fixture and can never become performance evidence.
#include "rsb/pipeline.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
namespace rsb {
namespace {
long long host_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}
struct Pipeline::Impl {
    Config c; PipelineOptions o; std::size_t n; int state=0; long long ready_at=0, started=0;
    std::vector<std::vector<std::uint16_t>> frames; std::vector<std::uint8_t> flags; bool flags_prepared=false, flag_job=false;
    HostTimes host; StageTimes last; bool epoch=false;
    double detect_us() const {
        double scale=double(n)/65536, N=c.training_cells(), block=o.block_x==32?.9:o.block_x==8?1.1:1;
        switch(o.algorithm) {
            case Algorithm::direct: return scale*(40+8*N)*block;
            case Algorithm::shared: return scale*(100+5*N)*block;
            default: return scale*500;
        }
    }
    double return_us() const { return (double(n)/65536)*(o.output==Output::compact?80:200); }
};
Pipeline::Pipeline(Config c,PipelineOptions o):impl(new Impl{c,o,std::size_t(c.height)*c.width}) {
    c.validate();
    if(o.block_x<1||o.block_y<1||o.block_x*o.block_y>1024||o.padding<0||o.padding>1||o.batch_frames<1||o.batch_frames>8)
        throw std::invalid_argument("Invalid block, padding or batch");
}
Pipeline::~Pipeline()=default;
void Pipeline::submit(const std::vector<std::uint16_t>& p) { submit_batch({&p}); }
void Pipeline::submit_batch(const std::vector<const std::vector<std::uint16_t>*>& batch) {
    auto& v=*impl; if(v.state) throw std::logic_error("Slot still owned by previous frame");
    if(batch.empty()||int(batch.size())>v.o.batch_frames) throw std::invalid_argument("Batch size out of range");
    for(auto p:batch) if(p->size()!=v.n) throw std::invalid_argument("Input size mismatch");
    v.flags_prepared=false; v.flag_job=false; v.state=1; v.host={};
    v.frames.clear(); for(auto p:batch) v.frames.push_back(*p);
    v.host.pack_done_ns=host_now(); v.host.submit_ns=v.host.pack_done_ns; v.started=v.host.submit_ns;
    v.last={}; v.last.h2d_ms=.02f*batch.size(); v.last.detection_ms=float(v.detect_us()*batch.size()/1000); v.last.return_ms=float(v.return_us()*batch.size()/1000);
    if(v.o.algorithm==Algorithm::sat64||v.o.algorithm==Algorithm::sat32) {
        v.last.sat_rows_ms=v.last.detection_ms*.3f; v.last.sat_transpose_ms=v.last.detection_ms*.2f;
        v.last.sat_scan_ms=v.last.detection_ms*.3f; v.last.sat_query_ms=v.last.detection_ms*.2f;
    }
    if(v.o.output==Output::compact) { v.last.compact_ms=v.last.return_ms*.6f; v.last.count_d2h_ms=v.last.return_ms*.2f; v.last.list_d2h_ms=v.last.return_ms*.2f; }
    v.ready_at=v.started+(long long)((v.last.h2d_ms+v.last.detection_ms+v.last.return_ms)*1e6f);
    v.host.count_observed_ns=v.o.output==Output::compact?v.ready_at:0;
    if(v.epoch) {
        double base=(v.started%1000000000LL)/1e6;
        v.last.gpu_start_ms=base; v.last.gpu_uploaded_ms=base+v.last.h2d_ms; v.last.gpu_detected_ms=v.last.gpu_uploaded_ms+v.last.detection_ms;
        v.last.gpu_finished_ms=v.last.gpu_detected_ms+v.last.return_ms;
    }
}
void Pipeline::prepare_flags(const std::vector<std::uint8_t>& flags) {
    auto& v=*impl; if(v.state) throw std::logic_error("Slot is still owned");
    if(flags.size()!=v.n||std::any_of(flags.begin(),flags.end(),[](std::uint8_t x){return x>1;})) throw std::invalid_argument("Invalid artificial flags");
    v.flags=flags; v.flags_prepared=true;
}
void Pipeline::submit_return() {
    auto& v=*impl; if(v.state||!v.flags_prepared) throw std::logic_error("Prepare flags on an idle slot first");
    v.state=1; v.flag_job=true; v.host={}; v.host.submit_ns=host_now(); v.last={}; v.last.return_ms=float(v.return_us()/1000);
    if(v.o.output==Output::compact) { v.last.compact_ms=v.last.return_ms*.6f; v.last.count_d2h_ms=v.last.return_ms*.2f; v.last.list_d2h_ms=v.last.return_ms*.2f; }
    v.ready_at=v.host.submit_ns+(long long)(v.return_us()*1000); v.host.count_observed_ns=v.o.output==Output::compact?v.ready_at:0;
}
bool Pipeline::poll() { if(!impl->state) throw std::logic_error("No submitted frame"); return host_now()>=impl->ready_at; }
std::vector<Detection> Pipeline::take_batch() {
    auto& v=*impl; if(!poll()) throw std::logic_error("Frame is not Host ready");
    std::vector<Detection> out;
    if(v.flag_job) {
        Detection d; for(std::uint32_t i=0;i<v.n;++i) if(v.flags[i]) d.indices.push_back(i);
        out.push_back(std::move(d));
    } else for(const auto& frame:v.frames) {
        auto d=reference_boxes(frame,v.c);
        if(std::getenv("RSB_FIXTURE_FAULT")&&!d.indices.empty()) d.indices.pop_back(); // Proves gates stop a wrong list.
        if(!v.o.diagnostic) { d.sums.clear(); d.flags.clear(); }
        out.push_back(std::move(d));
    }
    v.state=0; return out;
}
Detection Pipeline::take() {
    if(impl->frames.size()>1) throw std::logic_error("Use take_batch for a multi-frame batch");
    return std::move(take_batch().front());
}
StageTimes Pipeline::times() const { return impl->last; }
HostTimes Pipeline::host_times() const { return impl->host; }
Resources Pipeline::resources() const {
    Resources r; r.registers=32; r.active_blocks_per_sm=1; r.device_bytes=3*impl->n; r.pinned_bytes=7*impl->n; return r;
}
struct GpuClock::Impl {};
GpuClock::GpuClock():impl(new Impl) {}
GpuClock::~GpuClock()=default;
void Pipeline::set_timeline_origin(const GpuClock&) { impl->epoch=true; }
Detection cuda_detect(const std::vector<std::uint16_t>& p,const Config& c,PipelineOptions o) {
    o.diagnostic=true; Pipeline v(c,o); v.submit(p); while(!v.poll()) {} return v.take();
}
void cuda_validate_primitives() {}
std::string environment_json() { return "{\"backend\":\"cpu_fixture\",\"name\":\"cpu_fixture\"}"; }
Detection cuda_direct(const std::vector<std::uint16_t>& p,const Config& c) { return reference(p,c); }
}
