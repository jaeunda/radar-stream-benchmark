#include "rsb/pipeline.hpp"
#include "rsb/errors.hpp"
#include "rsb/replay.hpp"
#include "rsb/synthetic.hpp"
#include "detection_cases.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
namespace {
using rsb::ConfigError; using rsb::CorrectnessError; using rsb::WriteError;
using Args=std::map<std::string,std::string>;
Args parse(int argc,char** argv) {
    Args a;
    for(int i=2;i<argc;i+=2) {
        if(std::string(argv[i]).rfind("--",0)||i+1>=argc) throw ConfigError("Expected --key value pairs");
        a[argv[i]+2]=argv[i+1];
    }
    return a;
}
std::string need(const Args& a,const std::string& key) {
    auto it=a.find(key); if(it==a.end()) throw ConfigError("Missing --"+key); return it->second;
}
std::string opt(const Args& a,const std::string& key,const std::string& fallback) {
    auto it=a.find(key); return it==a.end()?fallback:it->second;
}
rsb::Algorithm algorithm(const std::string& s) {
    if(s=="direct") return rsb::Algorithm::direct; if(s=="shared") return rsb::Algorithm::shared;
    if(s=="sat64") return rsb::Algorithm::sat64; if(s=="sat32") return rsb::Algorithm::sat32;
    throw ConfigError("Unknown algorithm "+s);
}
rsb::Output output(const std::string& s) {
    if(s=="flags_cpu") return rsb::Output::flags_cpu; if(s=="compact") return rsb::Output::compact;
    throw ConfigError("Unknown output "+s);
}
using Frames=std::vector<std::vector<uint16_t>>;
Frames load_bank(const std::string& path,size_t n) {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    if(!input) throw ConfigError("Cannot read bank "+path);
    const auto bytes=input.tellg();
    if(bytes<=0||size_t(bytes)%(2*n)) throw ConfigError("Bank size mismatch "+path);
    input.seekg(0);
    Frames bank(size_t(bytes)/(2*n),std::vector<uint16_t>(n));
    for(auto& p:bank) input.read(reinterpret_cast<char*>(p.data()),2*n);
    return bank;
}
std::vector<std::map<std::string,std::string>> read_tsv(const std::string& path) {
    std::ifstream in(path); if(!in) throw ConfigError("Cannot read "+path);
    std::string line; std::vector<std::string> head; std::vector<std::map<std::string,std::string>> rows;
    auto split=[](const std::string& s) { std::vector<std::string> v; std::stringstream t(s); std::string c; while(std::getline(t,c,'\t')) v.push_back(c); return v; };
    if(!std::getline(in,line)) throw ConfigError("Empty "+path);
    head=split(line);
    while(std::getline(in,line)) {
        auto cells=split(line); if(cells.size()!=head.size()) throw ConfigError("Malformed row in "+path);
        std::map<std::string,std::string> row; for(size_t i=0;i<head.size();++i) row[head[i]]=cells[i];
        rows.push_back(row);
    }
    return rows;
}
size_t count_diff(const std::vector<uint32_t>& a,const std::vector<uint32_t>& b) {
    size_t d=a.size()>b.size()?a.size()-b.size():b.size()-a.size();
    for(size_t i=0;i<std::min(a.size(),b.size());++i) d+=a[i]!=b[i];
    return d;
}
size_t count_diff(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b) {
    size_t d=a.size()!=b.size()?std::max(a.size(),b.size()):0;
    for(size_t i=0;i<std::min(a.size(),b.size());++i) d+=a[i]!=b[i];
    return d;
}
void finish_write(std::ofstream& out,const std::string& path) { out.close(); if(!out) throw WriteError("Output write failed "+path); }
const char* names[]={"direct","shared","sat64","sat32"};
const char* outputs[]={"flags_cpu","compact"};

int env(const Args& a) {
    std::ofstream out(need(a,"out")); if(!out) throw WriteError("Cannot write environment");
    out<<rsb::environment_json()<<'\n'; finish_write(out,need(a,"out")); return 0;
}
// E0: every contract case on every path, with the failing input preserved on mismatch.
int correctness(const Args& a) {
    const std::string path=need(a,"out");
    std::ofstream out(path); if(!out) throw WriteError("Cannot write correctness");
    out<<"case,height,width,guard,training,algorithm,output,block_x,block_y,padding,batch,cells,candidates,expected_candidates,sum_mismatches,flag_mismatches,list_mismatches\n";
    rsb::cuda_validate_primitives();
    auto cases=rsb_test::detection_cases();
    std::mt19937 rng(20261030);
    for(auto dims:{std::pair<int,int>{65,97},{257,259},{1024,1024}})
        for(int t:{1,4,8,16}) {
            rsb_test::Case c{dims.first==1024?"maximum_value_1024":"random_"+std::to_string(dims.first),{dims.first,dims.second,2,t,283684733},{},{}};
            c.power.resize(size_t(dims.first)*dims.second);
            for(auto& x:c.power) x=dims.first==1024?65535:rng()%65536;
            cases.push_back(std::move(c));
        }
    size_t bad=0; const std::string failures=opt(a,"failures",path+".failure");
    for(size_t index=0;index<cases.size();++index) {
        const auto& c=cases[index]; const auto expected=rsb::reference(c.power,c.config);
        auto report=[&](const std::string& alg,const std::string& ret,int bx,int by,int pad,int batch,const rsb::Detection& d) {
            auto sums=count_diff(expected.sums,d.sums),flags=count_diff(expected.flags,d.flags),list=count_diff(expected.indices,d.indices);
            out<<c.name<<','<<c.config.height<<','<<c.config.width<<','<<c.config.guard<<','<<c.config.training<<','<<alg<<','<<ret<<','<<bx<<','<<by<<','<<pad<<','<<batch<<','
               <<expected.flags.size()<<','<<d.indices.size()<<','<<expected.indices.size()<<','<<sums<<','<<flags<<','<<list<<'\n';
            if(sums||flags||list) {
                if(!bad) { std::ofstream dump(failures+".bin",std::ios::binary); dump.write(reinterpret_cast<const char*>(c.power.data()),c.power.size()*2); }
                ++bad;
            }
        };
        for(int alg=0;alg<4;++alg) for(int ret=0;ret<2;++ret) for(auto shape:{std::pair<int,int>{16,16},{32,8},{8,32}}) for(int pad:{0,1}) {
            rsb::PipelineOptions o{rsb::Algorithm(alg),rsb::Output(ret),shape.first,shape.second,pad,true};
            report(names[alg],outputs[ret],shape.first,shape.second,pad,1,rsb::cuda_detect(c.power,c.config,o));
        }
        // Full and partial batches return each frame's own list.
        for(int alg:{0,2}) for(int ret=0;ret<2;++ret) for(int k:{2,4,8}) {
            rsb::PipelineOptions o{rsb::Algorithm(alg),rsb::Output(ret),32,8,0,true,k};
            rsb::Pipeline pipeline(c.config,o);
            for(int used:{k,k-1}) {
                std::vector<const std::vector<uint16_t>*> group(used,&c.power);
                pipeline.submit_batch(group); while(!pipeline.poll()) {}
                for(auto& d:pipeline.take_batch()) report(names[alg],outputs[ret],32,8,0,used,d);
            }
        }
    }
    finish_write(out,path);
    if(bad) throw CorrectnessError(std::to_string(bad)+" correctness rows disagree; see "+path);
    return 0;
}
struct Job {
    std::map<std::string,std::string> row; rsb::Config c; rsb::PipelineOptions o;
    bool flags_only=false; int calls=1; size_t cursor=0; std::vector<uint8_t> flags; std::vector<uint32_t> list;
    Frames* bank=nullptr; std::vector<rsb::Detection>* oracle=nullptr; std::unique_ptr<rsb::Pipeline> pipeline;
    double density=0; size_t k=0; bool saturated=false;
};
void artificial(Job& j) {
    int size=j.c.height,r=j.c.radius(); size_t n=size_t(size)*size;
    size_t requested=size_t(std::floor(j.density*n+.5));
    std::vector<uint32_t> positions;
    for(int y=r;y<size-r;++y) for(int x=r;x<size-r;++x) positions.push_back(y*size+x);
    j.saturated=requested>positions.size(); j.k=std::min(requested,positions.size());
    if(j.row["layout"]=="clustered") std::stable_sort(positions.begin(),positions.end(),[&](uint32_t a,uint32_t b) {
        auto distance=[&](uint32_t i){return std::max(std::abs(int(i/size)-size/2),std::abs(int(i%size)-size/2));};
        return distance(a)<distance(b);
    });
    else { std::mt19937 rng(std::stoul(j.row["seed"])); std::shuffle(positions.begin(),positions.end(),rng); }
    j.flags.assign(n,0); for(size_t i=0;i<j.k;++i) j.flags[positions[i]]=1;
    for(uint32_t i=0;i<n;++i) if(j.flags[i]) j.list.push_back(i);
}
// One process owns all pipelines, so paired rounds run seconds apart with shuffled order.
int micro_suite(const Args& a) {
    std::map<std::string,Frames> banks; std::map<std::string,std::vector<rsb::Detection>> oracles;
    std::map<std::string,Job> jobs; std::vector<std::string> ids;
    const int warmup=std::stoi(opt(a,"warmup","3"));
    if(warmup<3) throw ConfigError("Warm-up needs at least three calls");
    for(auto& row:read_tsv(need(a,"jobs"))) {
        Job& j=jobs[row["id"]]; j.row=row; ids.push_back(row["id"]);
        int size=std::stoi(row["size"]);
        j.c={size,size,2,std::stoi(row["t"]),std::stoull(row["a"])}; j.c.validate();
        j.o.algorithm=algorithm(row["algorithm"]); j.o.output=output(row["output"]);
        j.o.block_x=std::stoi(row["bx"]); j.o.block_y=std::stoi(row["by"]); j.o.padding=std::stoi(row["pad"]);
        j.o.stage_events=row["stage_events"]=="1"; j.calls=std::stoi(row["calls"]);
        if(j.calls<1) throw ConfigError("Invalid calls");
        j.flags_only=row["kind"]=="return"; if(!j.flags_only&&row["kind"]!="detect") throw ConfigError("Unknown job kind");
        if(j.flags_only) { j.density=std::stod(row["density"]); if(!std::isfinite(j.density)||j.density<0||j.density>1) throw ConfigError("Invalid density"); artificial(j); }
        else {
            auto& bank=banks[row["bank"]]; if(bank.empty()) bank=load_bank(row["bank"],size_t(size)*size);
            j.bank=&bank; auto key=row["bank"]+"|"+row["t"]+"|"+row["a"];
            auto& oracle=oracles[key];
            if(oracle.empty()) for(auto& p:bank) oracle.push_back(rsb::reference_boxes(p,j.c));
            j.oracle=&oracle;
        }
    }
    // Gate each exact configuration on every immutable input before timing.
    for(auto& id:ids) {
        Job& j=jobs[id];
        j.pipeline.reset(new rsb::Pipeline(j.c,j.o));
        if(j.flags_only) {
            j.pipeline->prepare_flags(j.flags);
            for(int i=0;i<warmup;++i) { j.pipeline->submit_return(); while(!j.pipeline->poll()) {} if(j.pipeline->take().indices!=j.list) throw CorrectnessError("Artificial list mismatch "+id); }
        } else {
            auto d=j.o; d.diagnostic=true; rsb::Pipeline gate(j.c,d);
            for(size_t i=0;i<j.bank->size();++i) {
                gate.submit((*j.bank)[i]); while(!gate.poll()) {}
                auto r=gate.take(); auto& e=(*j.oracle)[i];
                if(r.sums!=e.sums||r.flags!=e.flags||r.indices!=e.indices) throw CorrectnessError("Configuration correctness gate failed "+id);
            }
            for(int i=0;i<warmup;++i) { j.pipeline->submit((*j.bank)[i%j.bank->size()]); while(!j.pipeline->poll()) {} j.pipeline->take(); }
        }
    }
    const std::string path=need(a,"out");
    std::ofstream out(path); if(!out) throw WriteError("Cannot write rounds");
    out<<"round,job,calls,host_ms,h2d_ms,detection_ms,return_ms,compact_ms,count_d2h_ms,list_d2h_ms,count_wait_ms,sat_rows_ms,sat_transpose_ms,sat_scan_ms,sat_query_ms,candidates,d2h_bytes\n";
    std::vector<std::string> rows;
    for(auto& entry:read_tsv(need(a,"order"))) {
        auto found=jobs.find(entry["job"]); if(found==jobs.end()) throw ConfigError("Unknown job in order");
        Job& j=found->second; auto& p=*j.pipeline; const size_t n=size_t(j.c.height)*j.c.width;
        double elapsed=0,h2d=0,detect=0,ret=0,compact=0,count_d2h=0,list_d2h=0,wait=0,rows_ms=0,trans=0,scan=0,query=0; size_t candidates=0,bytes=0;
        for(int call=0;call<j.calls;++call) {
            auto begin=rsb::now_ns();
            if(j.flags_only) p.submit_return(); else p.submit((*j.bank)[j.cursor++%j.bank->size()]);
            while(!p.poll()) {}
            auto result=p.take();
            elapsed+=(rsb::now_ns()-begin)/1e6;
            auto t=p.times(); auto host=p.host_times();
            h2d+=t.h2d_ms; detect+=t.detection_ms; ret+=t.return_ms; compact+=t.compact_ms; count_d2h+=t.count_d2h_ms; list_d2h+=t.list_d2h_ms;
            rows_ms+=t.sat_rows_ms; trans+=t.sat_transpose_ms; scan+=t.sat_scan_ms; query+=t.sat_query_ms;
            if(host.count_observed_ns) wait+=(host.count_observed_ns-host.submit_ns)/1e6;
            candidates+=result.indices.size();
            bytes+=j.o.output==rsb::Output::compact?4+4*result.indices.size():n;
        }
        std::ostringstream row; double c=j.calls;
        row<<entry["round"]<<','<<entry["job"]<<','<<j.calls<<','<<elapsed/c<<','<<h2d/c<<','<<detect/c<<','<<ret/c<<','<<compact/c<<','<<count_d2h/c<<','<<list_d2h/c<<','<<wait/c<<','
           <<rows_ms/c<<','<<trans/c<<','<<scan/c<<','<<query/c<<','<<candidates<<','<<bytes/j.calls<<'\n';
        rows.push_back(row.str());
    }
    for(auto& r:rows) out<<r;
    finish_write(out,path);
    std::ofstream res(path+".resources.csv"); if(!res) throw WriteError("Cannot write resources");
    res<<"job,threads_per_block,registers,static_shared_bytes,dynamic_shared_bytes,active_blocks_per_sm,device_bytes_per_slot,pinned_bytes_per_slot,candidates_per_frame,actual_density,saturated\n";
    for(auto& id:ids) {
        Job& j=jobs[id]; auto r=j.pipeline->resources(); size_t n=size_t(j.c.height)*j.c.width;
        res<<id<<','<<j.o.block_x*j.o.block_y<<','<<r.registers<<','<<r.static_shared_bytes<<','<<r.dynamic_shared_bytes<<','<<r.active_blocks_per_sm<<','<<r.device_bytes<<','<<r.pinned_bytes<<','
           <<j.k<<','<<double(j.k)/n<<','<<j.saturated<<'\n';
    }
    finish_write(res,path+".resources.csv");
    // Correctness after timing: the same pipelines still return the frozen lists.
    for(auto& id:ids) {
        Job& j=jobs[id]; auto& p=*j.pipeline;
        if(j.flags_only) { p.submit_return(); while(!p.poll()) {} if(p.take().indices!=j.list) throw CorrectnessError("Post-timing list mismatch "+id); continue; }
        for(size_t i=0;i<j.bank->size();++i) { p.submit((*j.bank)[i]); while(!p.poll()) {} if(p.take().indices!=(*j.oracle)[i].indices) throw CorrectnessError("Post-timing mismatch "+id); }
    }
    return 0;
}
int generate(const Args& a) {
    const std::string out=need(a,"out"); const auto seed=std::stoull(need(a,"seed"));
    std::stringstream sizes(need(a,"sizes")); std::string item;
    while(std::getline(sizes,item,',')) {
        const auto colon=item.find(':'); if(colon==std::string::npos) throw ConfigError("Expected size:frames");
        const int size=std::stoi(item.substr(0,colon)),frames=std::stoi(item.substr(colon+1));
        if(size<16||size>1024||frames<1) throw ConfigError("Invalid bank shape");
        const auto path=out+"/bank-"+std::to_string(size)+".bin";
        const auto clipped=rsb::write_bank(path,size,seed+size,frames);
        std::ofstream meta(out+"/bank-"+std::to_string(size)+".json");
        meta<<"{\"file\":\"bank-"<<size<<".bin\",\"height\":"<<size<<",\"width\":"<<size<<",\"dtype\":\"<u2\",\"axes\":[\"range_bin\",\"doppler_bin\"],\"frames\":"<<frames
            <<",\"scale\":128,\"seed\":"<<seed+size<<",\"generator\":\"mt19937_64 seed_seq, Box-Muller\",\"clipping_count\":"<<clipped<<",\"clipping_fraction\":"<<double(clipped)/(double(size)*size*frames)<<",\"targets\":[";
        auto targets=rsb::default_targets(size);
        for(size_t i=0;i<targets.size();++i) meta<<(i?",":"")<<"{\"y\":"<<targets[i].y<<",\"x\":"<<targets[i].x<<",\"snr_db\":"<<targets[i].snr_db<<"}";
        meta<<"]}\n"; finish_write(meta,path);
    }
    return 0;
}
double quantile(std::vector<double> v,double p) {
    if(v.empty()) return std::nan("");
    std::sort(v.begin(),v.end()); const double at=(v.size()-1)*p; const size_t lo=size_t(std::floor(at)),hi=size_t(std::ceil(at));
    return v[lo]+(v[hi]-v[lo])*(at-lo);
}
std::string number(double v) {
    if(!std::isfinite(v)) return "null";
    std::ostringstream s; s<<std::setprecision(12)<<v; return s.str();
}
struct Summary { int load=0,repeat=0; bool passed=false,host_limited=false; double p95=0,miss=0; std::string json; };
struct Window { size_t completed=0; std::vector<double> latency,wait; };
const long long deadline_ns=10000000;
Summary summarize(const std::vector<rsb::Frame>& frames,int load,int repeat,double seconds,const std::string& mode,bool burst,int batch,int streams,const std::string& file) {
    Summary s; s.load=load; s.repeat=repeat;
    std::vector<double> latency,issued,collect; size_t dropped=0,failed=0,misses=0; int depth=0; double batch_sum=0; size_t batches=0,partial=0;
    std::map<int,std::pair<size_t,size_t>> sensors; long long first=frames.front().scheduled_ns,last=first;
    for(auto& f:frames) { first=std::min(first,f.scheduled_ns); last=std::max(last,f.scheduled_ns); }
    const double span=(last-first)/1e9; Window head,tail;
    for(auto& f:frames) {
        const std::string status=f.status; bool done=status=="completed",miss=!done||f.host_ready_ns-f.scheduled_ns>deadline_ns;
        if(status!="completed"&&status!="dropped"&&status!="failed") throw std::runtime_error("Unfinished cohort");
        dropped+=status=="dropped"; failed+=status=="failed"; misses+=miss; depth=std::max(depth,f.queue_depth);
        if(f.enqueued_ns) issued.push_back((f.enqueued_ns-f.scheduled_ns)/1e6);
        auto& sensor=sensors[f.sensor_id]; sensor.first+=miss; ++sensor.second;
        if(done) {
            const double l=(f.host_ready_ns-f.scheduled_ns)/1e6,w=(f.dequeued_ns-f.enqueued_ns)/1e6,at=(f.scheduled_ns-first)/1e9;
            latency.push_back(l); collect.push_back((f.batch_submit_ns-f.dequeued_ns)/1e6);
            batch_sum+=f.batch_size; ++batches; partial+=f.batch_size<batch;
            if(at<20) { head.latency.push_back(l); head.wait.push_back(w); }
            if(at>=std::max(0.,span-20)) { tail.latency.push_back(l); tail.wait.push_back(w); }
        }
    }
    double worst=0; for(auto& e:sensors) worst=std::max(worst,double(e.second.first)/e.second.second);
    s.p95=quantile(latency,.95); s.miss=double(misses)/frames.size(); s.host_limited=quantile(issued,.99)>1;
    s.passed=std::isfinite(s.p95)&&s.p95<=10&&s.miss<=.01;
    auto window=[](const Window& w) { return "{\"completed\":"+std::to_string(w.latency.size())+",\"latency_p95_ms\":"+number(quantile(w.latency,.95))+",\"queue_wait_p95_ms\":"+number(quantile(w.wait,.95))+"}"; };
    std::ostringstream j;
    j<<"{\"load\":"<<load<<",\"repeat\":"<<repeat<<",\"file\":\""<<file<<"\",\"mode\":\""<<mode<<"\",\"seconds\":"<<number(seconds)<<",\"burst\":"<<(burst?"true":"false")<<",\"batch\":"<<batch<<",\"streams\":"<<streams
     <<",\"scheduled\":"<<frames.size()<<",\"completed\":"<<latency.size()<<",\"dropped\":"<<dropped<<",\"failed\":"<<failed<<",\"miss_rate\":"<<number(s.miss)
     <<",\"p50_ms\":"<<number(quantile(latency,.5))<<",\"p95_ms\":"<<number(s.p95)<<",\"p99_ms\":"<<number(quantile(latency,.99))
     <<",\"issuance_p50_ms\":"<<number(quantile(issued,.5))<<",\"issuance_p95_ms\":"<<number(quantile(issued,.95))<<",\"issuance_p99_ms\":"<<number(quantile(issued,.99))
     <<",\"host_replay_limited\":"<<(s.host_limited?"true":"false")<<",\"worst_sensor_miss_rate\":"<<number(worst)<<",\"max_queue_depth\":"<<depth
     <<",\"throughput_completed_fps\":"<<number(latency.size()/seconds)<<",\"mean_batch_size\":"<<number(batches?batch_sum/batches:std::nan(""))<<",\"partial_batches\":"<<partial
     <<",\"collection_wait_p95_ms\":"<<number(quantile(collect,.95))<<",\"first_20s\":"<<window(head)<<",\"last_20s\":"<<window(tail)<<",\"passed\":"<<(s.passed?"true":"false")<<"}";
    s.json=j.str(); return s;
}
// One configuration held open across trials; every trial starts with a warm-up cohort
// and then a fresh empty queue and a new time base.
class Bench {
public:
    Bench(const Args& a,bool timeline):timeline_(timeline),
        size_(std::stoi(need(a,"size"))),streams_(std::stoi(need(a,"streams"))),batch_(std::stoi(opt(a,"batch","1"))),
        warm_(std::stod(opt(a,"warmup-seconds","3"))),wait_(std::stoll(opt(a,"batch-wait-us","1000"))*1000),
        c_{size_,size_,2,std::stoi(need(a,"t")),std::stoull(need(a,"a"))} {
        if((streams_!=1&&streams_!=2&&streams_!=4)||warm_<=0||(batch_!=1&&batch_!=2&&batch_!=4&&batch_!=8)) throw ConfigError("Invalid streams/warm-up/batch");
        c_.validate();
        o_.algorithm=algorithm(need(a,"algorithm")); o_.output=output(need(a,"output"));
        o_.block_x=std::stoi(need(a,"bx")); o_.block_y=std::stoi(need(a,"by")); o_.padding=std::stoi(need(a,"pad")); o_.batch_frames=batch_;
        bank_=load_bank(need(a,"bank"),size_t(size_)*size_);
        for(auto& p:bank_) oracle_.push_back(rsb::reference_boxes(p,c_));
        auto d=o_; d.diagnostic=true; d.batch_frames=1; rsb::Pipeline gate(c_,d);
        for(size_t i=0;i<bank_.size();++i) {
            gate.submit(bank_[i]); while(!gate.poll()) {} auto r=gate.take();
            if(r.sums!=oracle_[i].sums||r.flags!=oracle_[i].flags||r.indices!=oracle_[i].indices) throw CorrectnessError("Configuration correctness gate failed");
        }
        for(int i=0;i<streams_;++i) slots_.emplace_back(new rsb::Pipeline(c_,o_));
        if(timeline_) for(auto& slot:slots_) slot->set_timeline_origin(clock_);
    }
    Summary trial(const std::string& mode,int load,int repeat,double seconds,bool burst,const std::string& path) {
        if(load<1||!std::isfinite(seconds)||seconds<=0) throw ConfigError("Invalid load or duration");
        const bool host_only=mode=="replay_host";
        const size_t capacity=size_t(std::ceil(std::max(seconds,warm_)*20)+1)*load;
        std::vector<rsb::HostTimes> timing(capacity); std::vector<rsb::StageTimes> gpu(capacity);
        std::vector<std::vector<size_t>> assigned(streams_);
        auto submit=[&](int slot,const std::vector<size_t>& group) {
            assigned[slot]=group; if(host_only) return;
            std::vector<const std::vector<uint16_t>*> input; for(auto i:group) input.push_back(&bank_[i%bank_.size()]);
            slots_[slot]->submit_batch(input);
        };
        auto finish=[&](int slot) {
            if(host_only) return true;
            if(!slots_[slot]->poll()) return false;
            slots_[slot]->take_batch();
            auto host=slots_[slot]->host_times();
            for(auto i:assigned[slot]) { timing[i]=host; if(timeline_) gpu[i]=slots_[slot]->times(); }
            return true;
        };
        rsb::ReplayConfig warmup{load,streams_,8,warm_,burst,batch_,wait_};
        for(auto& f:rsb::replay(warmup,submit,finish)) if(std::string(f.status)=="failed") throw std::runtime_error("Replay warmup failed");
        std::fill(timing.begin(),timing.end(),rsb::HostTimes{});
        rsb::ReplayConfig measured=warmup; measured.duration_s=seconds;
        auto frames=rsb::replay(measured,submit,finish);
        std::ofstream out(path); if(!out) throw WriteError("Cannot write frames");
        out<<"sensor_id,frame_id,slot,batch_id,batch_size,scheduled_ns,enqueued_ns,dequeued_ns,batch_first_ns,batch_submit_ns,host_ready_ns,queue_depth,status,deadline_miss,pack_done_ns,submit_ns,count_observed_ns,gpu_start_ms,gpu_uploaded_ms,gpu_detected_ms,gpu_finished_ms\n";
        for(size_t i=0;i<frames.size();++i) {
            auto& f=frames[i];
            out<<f.sensor_id<<','<<f.frame_id<<','<<f.slot<<','<<f.batch_id<<','<<f.batch_size<<','<<f.scheduled_ns<<','<<f.enqueued_ns<<','<<f.dequeued_ns<<','<<f.batch_first_ns<<','<<f.batch_submit_ns<<','<<f.host_ready_ns<<','<<f.queue_depth<<','<<f.status<<','
               <<(std::string(f.status)!="completed"||f.host_ready_ns-f.scheduled_ns>deadline_ns)<<','<<timing[i].pack_done_ns<<','<<timing[i].submit_ns<<','<<timing[i].count_observed_ns<<','
               <<gpu[i].gpu_start_ms<<','<<gpu[i].gpu_uploaded_ms<<','<<gpu[i].gpu_detected_ms<<','<<gpu[i].gpu_finished_ms<<'\n';
        }
        finish_write(out,path);
        const auto name=path.substr(path.find_last_of('/')+1);
        return summarize(frames,load,repeat,seconds,mode,burst,batch_,streams_,name);
    }
    void recheck() {
        for(size_t i=0;i<bank_.size();++i) {
            slots_[0]->submit(bank_[i]); while(!slots_[0]->poll()) {}
            if(slots_[0]->take().indices!=oracle_[i].indices) throw CorrectnessError("Post-measurement mismatch");
        }
    }
    void resources(const std::string& path) {
        auto r=slots_[0]->resources(); std::ofstream res(path);
        res<<"{\"registers\":"<<r.registers<<",\"dynamic_shared_bytes\":"<<r.dynamic_shared_bytes<<",\"active_blocks_per_sm\":"<<r.active_blocks_per_sm<<",\"device_bytes_per_slot\":"<<r.device_bytes<<",\"pinned_bytes_per_slot\":"<<r.pinned_bytes<<",\"slots\":"<<streams_<<"}\n";
        finish_write(res,path);
    }
private:
    bool timeline_; int size_,streams_,batch_; double warm_; long long wait_; rsb::Config c_; rsb::PipelineOptions o_;
    Frames bank_; std::vector<rsb::Detection> oracle_; rsb::GpuClock clock_; std::vector<std::unique_ptr<rsb::Pipeline>> slots_;
};
void write_trials(const std::string& path,const std::vector<Summary>& trials) {
    std::ofstream out(path); if(!out) throw WriteError("Cannot write trials");
    out<<"[\n"; for(size_t i=0;i<trials.size();++i) out<<trials[i].json<<(i+1<trials.size()?",\n":"\n"); out<<"]\n"; finish_write(out,path);
}
int replay_single(const Args& a) {
    const std::string mode=need(a,"mode"),path=need(a,"out");
    if(mode!="replay"&&mode!="timeline") throw ConfigError("Unknown replay mode");
    Bench bench(a,mode=="timeline");
    auto s=bench.trial(mode,std::stoi(need(a,"sensors")),0,std::stod(need(a,"seconds")),opt(a,"burst","0")=="1",path);
    write_trials(path+".json",{s}); bench.resources(path+".resources.json"); bench.recheck();
    return 0;
}
int replay_check(const Args& a) {
    // Dummy consumer: the Host supply alone, with no device work between frames.
    const std::string out=need(a,"out"); Bench bench(a,false); std::vector<Summary> trials;
    std::stringstream loads(need(a,"loads")); std::string item;
    while(std::getline(loads,item,',')) {
        const int load=std::stoi(item);
        trials.push_back(bench.trial("replay_host",load,0,std::stod(need(a,"seconds")),false,out+"/host-m"+item+".csv"));
    }
    write_trials(out+"/trials.json",trials); return 0;
}
// Coarse ascent until two consecutive failures, bisection of the pass/fail interval, then
// the final pass and the next integer repeated. Results are never inferred across loads.
int capacity_search(const Args& a) {
    const std::string out=need(a,"out"),label=need(a,"label"); const double seconds=std::stod(need(a,"seconds"));
    const int cap=std::stoi(need(a,"cap")),repeats=std::stoi(need(a,"repeats")),budget=std::stoi(opt(a,"max-trials","40"));
    Bench bench(a,false); std::vector<Summary> trials; std::vector<int> ladder{1,4};
    std::stringstream loads(need(a,"ladder")); std::string item; while(std::getline(loads,item,',')) ladder.push_back(std::stoi(item));
    std::sort(ladder.begin(),ladder.end()); ladder.erase(std::unique(ladder.begin(),ladder.end()),ladder.end());
    auto measure=[&](int load) {
        int repeat=0; for(auto& t:trials) repeat+=t.load==load;
        auto s=bench.trial("replay",load,repeat,seconds,false,out+"/"+label+"-m"+std::to_string(load)+"-r"+std::to_string(repeat)+".csv");
        std::cout<<"  "<<label<<" M="<<load<<" repeat "<<repeat<<": p95 "<<number(s.p95)<<" ms, miss "<<number(s.miss)<<", "<<(s.passed?"pass":"fail")<<std::endl;
        trials.push_back(s); return s.passed;
    };
    auto group=[&]() { std::map<int,std::pair<int,bool>> g; for(auto& t:trials) { auto it=g.emplace(t.load,std::make_pair(0,true)).first; ++it->second.first; it->second.second=it->second.second&&t.passed; } return g; };
    int failures=0;
    for(int load:ladder) { if(load>cap) break; failures=measure(load)?0:failures+1; if(failures==2) break; }
    bool closed=false;
    for(int step=0;step<budget;++step) {
        auto g=group(); int low=-1; for(auto& e:g) if(e.second.second) low=std::max(low,e.first);
        if(low<0) { closed=true; break; }
        int upper=-1; for(auto& e:g) if(e.first>low) { upper=e.first; break; }
        if(low<cap&&upper<0) { measure(std::min(cap,std::max(low+1,low*2))); continue; }
        if(low<cap&&upper-low>1) { measure((low+upper)/2); continue; }
        if(g[low].first<repeats) { measure(low); continue; }
        if(low>=cap) { closed=true; break; }
        if(g[low+1].first<repeats) { measure(low+1); continue; }
        closed=true; break;
    }
    auto g=group(); int best=-1; for(auto& e:g) if(e.second.first>=repeats&&e.second.second) best=e.first;
    std::string status=best<0?"no_confirmed_pass":best>=cap?"lower_bound":(g.count(best+1)&&g[best+1].first>=repeats)?"maximum_tested_pass":"adjacent_boundary_unconfirmed";
    bool monotone=true,limited=false;
    for(auto& e:g) if(best>0&&e.first<best&&!e.second.second) monotone=false;
    for(auto& t:trials) if(best>0&&t.load>=best&&t.load<=best+1&&t.host_limited) limited=true;
    write_trials(out+"/trials.json",trials);
    std::ofstream result(out+"/capacity.json");
    result<<"{\"status\":\""<<status<<"\",\"value\":"<<(best<0?std::string("null"):std::to_string(best))<<",\"nonmonotonic\":"<<(monotone?"false":"true")<<",\"host_replay_limited_near_boundary\":"<<(limited?"true":"false")<<",\"boundary_closed\":"<<(closed?"true":"false")<<"}\n";
    finish_write(result,out+"/capacity.json");
    bench.resources(out+"/resources.json"); bench.recheck();
    return 0;
}
}
int run_experiment(int argc,char** argv) {
    try {
        const std::string mode=argv[1]; const Args a=parse(argc,argv);
        if(mode=="env") return env(a);
        if(mode=="generate") return generate(a);
        if(mode=="validate") return correctness(a);
        if(mode=="function") return rsb::run_function(need(a,"out"),std::stoi(need(a,"frames")),std::stoull(need(a,"seed")),std::stoi(opt(a,"keep","8")));
        if(mode=="bench") return micro_suite(a);
        if(mode=="replay") return replay_single(a);
        if(mode=="replay-check") return replay_check(a);
        if(mode=="capacity") return capacity_search(a);
        throw ConfigError("Unknown command "+mode+"; use --help");
    }
    catch(const CorrectnessError& e) { std::cerr<<e.what()<<'\n'; return 3; }
    catch(const WriteError& e) { std::cerr<<e.what()<<'\n'; return 5; }
    catch(const std::invalid_argument& e) { std::cerr<<e.what()<<'\n'; return 2; }
    catch(const std::logic_error& e) { std::cerr<<e.what()<<'\n'; return 2; }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 4; }
}
