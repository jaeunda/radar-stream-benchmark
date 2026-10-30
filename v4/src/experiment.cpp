#include "rsb/pipeline.hpp"
#include "rsb/replay.hpp"
#include "detection_cases.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
// Exit codes follow the experiment contract: 2 configuration, 3 correctness,
// 4 CUDA/execution, 5 result writing. The orchestrator gates on these, not on stdout.
namespace {
struct ConfigError:std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct CorrectnessError:std::runtime_error { using std::runtime_error::runtime_error; };
struct WriteError:std::runtime_error { using std::runtime_error::runtime_error; };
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
// Every retained functional frame on every path, and the oracle count per frame.
int validate_suite(const Args& a) {
    const std::string path=need(a,"out");
    std::ofstream out(path),frames(path+".frames.csv"); if(!out||!frames) throw WriteError("Cannot write validation");
    out<<"name,algorithm,output,frames,candidates,sum_mismatches,flag_mismatches,list_mismatches\n";
    frames<<"name,frame,candidates\n";
    size_t bad=0;
    for(auto& job:read_tsv(need(a,"jobs"))) {
        rsb::Config c{std::stoi(job["height"]),std::stoi(job["width"]),std::stoi(job["guard"]),std::stoi(job["training"]),std::stoull(job["coefficient"])};
        c.validate();
        auto bank=load_bank(job["bank"],size_t(c.height)*c.width);
        std::vector<rsb::Detection> oracle; for(auto& p:bank) oracle.push_back(rsb::reference_boxes(p,c));
        for(size_t i=0;i<bank.size();++i) frames<<job["name"]<<','<<i<<','<<oracle[i].indices.size()<<'\n';
        for(int alg=0;alg<4;++alg) for(int ret=0;ret<2;++ret) {
            rsb::PipelineOptions o{rsb::Algorithm(alg),rsb::Output(ret),32,8,0,true};
            rsb::Pipeline pipeline(c,o); size_t sums=0,flags=0,list=0,candidates=0;
            for(size_t i=0;i<bank.size();++i) {
                pipeline.submit(bank[i]); while(!pipeline.poll()) {}
                auto d=pipeline.take();
                sums+=count_diff(oracle[i].sums,d.sums); flags+=count_diff(oracle[i].flags,d.flags); list+=count_diff(oracle[i].indices,d.indices);
                candidates+=d.indices.size();
            }
            out<<job["name"]<<','<<names[alg]<<','<<outputs[ret]<<','<<bank.size()<<','<<candidates<<','<<sums<<','<<flags<<','<<list<<'\n';
            bad+=sums+flags+list;
        }
    }
    finish_write(out,path); finish_write(frames,path+".frames.csv");
    if(bad) throw CorrectnessError("Functional frames disagree across paths");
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
int replay_mode(const Args& a) {
    const std::string mode=need(a,"mode");
    if(mode!="replay"&&mode!="replay_host"&&mode!="timeline") throw ConfigError("Unknown replay mode");
    const int size=std::stoi(need(a,"size")),streams=std::stoi(need(a,"streams")),load=std::stoi(need(a,"sensors")),batch=std::stoi(opt(a,"batch","1"));
    const double seconds=std::stod(need(a,"seconds")),warm=std::stod(opt(a,"warmup-seconds","3"));
    const bool burst=opt(a,"burst","0")=="1"; const long long wait=std::stoll(opt(a,"batch-wait-us","1000"))*1000;
    if((streams!=1&&streams!=2&&streams!=4)||load<1||!std::isfinite(seconds)||seconds<=0||warm<=0||(batch!=1&&batch!=2&&batch!=4&&batch!=8))
        throw ConfigError("Invalid streams/load/duration/batch");
    rsb::Config c{size,size,2,std::stoi(need(a,"t")),std::stoull(need(a,"a"))}; c.validate();
    rsb::PipelineOptions o; o.algorithm=algorithm(need(a,"algorithm")); o.output=output(need(a,"output"));
    o.block_x=std::stoi(need(a,"bx")); o.block_y=std::stoi(need(a,"by")); o.padding=std::stoi(need(a,"pad")); o.batch_frames=batch;
    auto bank=load_bank(need(a,"bank"),size_t(size)*size);
    std::vector<rsb::Detection> oracle; for(auto& p:bank) oracle.push_back(rsb::reference_boxes(p,c));
    rsb::GpuClock clock;
    { auto d=o; d.diagnostic=true; d.batch_frames=1; rsb::Pipeline gate(c,d);
      for(size_t i=0;i<bank.size();++i) { gate.submit(bank[i]); while(!gate.poll()) {} auto r=gate.take();
          if(r.sums!=oracle[i].sums||r.flags!=oracle[i].flags||r.indices!=oracle[i].indices) throw CorrectnessError("Configuration correctness gate failed"); } }
    std::vector<std::unique_ptr<rsb::Pipeline>> slots;
    for(int i=0;i<streams;++i) slots.emplace_back(new rsb::Pipeline(c,o));
    if(mode=="timeline") for(auto& slot:slots) slot->set_timeline_origin(clock);
    const size_t capacity=size_t(std::ceil(std::max(seconds,warm)*20)+1)*load;
    std::vector<rsb::HostTimes> timing(capacity); std::vector<rsb::StageTimes> gpu(capacity);
    std::vector<std::vector<size_t>> assigned(streams);
    auto submit=[&](int slot,const std::vector<size_t>& group) {
        assigned[slot]=group; if(mode=="replay_host") return;
        std::vector<const std::vector<uint16_t>*> input; for(auto i:group) input.push_back(&bank[i%bank.size()]);
        slots[slot]->submit_batch(input);
    };
    auto finish=[&](int slot) {
        if(mode=="replay_host") return true;
        if(!slots[slot]->poll()) return false;
        slots[slot]->take_batch();
        auto host=slots[slot]->host_times();
        for(auto i:assigned[slot]) { timing[i]=host; if(mode=="timeline") gpu[i]=slots[slot]->times(); }
        return true;
    };
    rsb::ReplayConfig warmup{load,streams,8,warm,burst,batch,wait};
    for(auto& f:rsb::replay(warmup,submit,finish)) if(std::string(f.status)=="failed") throw std::runtime_error("Replay warmup failed");
    std::fill(timing.begin(),timing.end(),rsb::HostTimes{});
    rsb::ReplayConfig measured=warmup; measured.duration_s=seconds;
    auto frames=rsb::replay(measured,submit,finish);
    const std::string path=need(a,"out");
    std::ofstream out(path); if(!out) throw WriteError("Cannot write frames");
    out<<"sensor_id,frame_id,slot,batch_id,batch_size,scheduled_ns,enqueued_ns,dequeued_ns,batch_first_ns,batch_submit_ns,host_ready_ns,queue_depth,status,deadline_miss,pack_done_ns,submit_ns,count_observed_ns,gpu_start_ms,gpu_uploaded_ms,gpu_detected_ms,gpu_finished_ms\n";
    for(size_t i=0;i<frames.size();++i) {
        auto& f=frames[i];
        out<<f.sensor_id<<','<<f.frame_id<<','<<f.slot<<','<<f.batch_id<<','<<f.batch_size<<','<<f.scheduled_ns<<','<<f.enqueued_ns<<','<<f.dequeued_ns<<','<<f.batch_first_ns<<','<<f.batch_submit_ns<<','<<f.host_ready_ns<<','<<f.queue_depth<<','<<f.status<<','
           <<(std::string(f.status)!="completed"||f.host_ready_ns-f.scheduled_ns>10000000)<<','<<timing[i].pack_done_ns<<','<<timing[i].submit_ns<<','<<timing[i].count_observed_ns<<','
           <<gpu[i].gpu_start_ms<<','<<gpu[i].gpu_uploaded_ms<<','<<gpu[i].gpu_detected_ms<<','<<gpu[i].gpu_finished_ms<<'\n';
    }
    finish_write(out,path);
    auto r=slots[0]->resources();
    std::ofstream res(path+".resources.json");
    res<<"{\"registers\":"<<r.registers<<",\"dynamic_shared_bytes\":"<<r.dynamic_shared_bytes<<",\"active_blocks_per_sm\":"<<r.active_blocks_per_sm<<",\"device_bytes_per_slot\":"<<r.device_bytes<<",\"pinned_bytes_per_slot\":"<<r.pinned_bytes<<",\"slots\":"<<streams<<"}\n";
    finish_write(res,path+".resources.json");
    if(mode!="replay_host") for(size_t i=0;i<bank.size();++i) {
        slots[0]->submit(bank[i]); while(!slots[0]->poll()) {}
        if(slots[0]->take().indices!=oracle[i].indices) throw CorrectnessError("Post-measurement mismatch");
    }
    return 0;
}
}
int main(int argc,char** argv) {
    try {
        if(argc<2) throw ConfigError("Usage: radar_experiment env|correctness|validate-suite|micro-suite|replay --key value ...");
        const std::string mode=argv[1]; const Args a=parse(argc,argv);
        if(mode=="env") return env(a);
        if(mode=="correctness") return correctness(a);
        if(mode=="validate-suite") return validate_suite(a);
        if(mode=="micro-suite") return micro_suite(a);
        if(mode=="replay") return replay_mode(a);
        throw ConfigError("Unknown mode "+mode);
    }
    catch(const CorrectnessError& e) { std::cerr<<e.what()<<'\n'; return 3; }
    catch(const WriteError& e) { std::cerr<<e.what()<<'\n'; return 5; }
    catch(const std::invalid_argument& e) { std::cerr<<e.what()<<'\n'; return 2; }
    catch(const std::logic_error& e) { std::cerr<<e.what()<<'\n'; return 2; }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 4; }
}
