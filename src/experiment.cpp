#include "rsb/pipeline.hpp"
#include "rsb/replay.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <cmath>

int main(int argc,char** argv) {
    try {
        if(argc!=19) throw std::invalid_argument("Usage: radar_experiment micro|replay H W g t A direct|shared|sat64 flags_cpu|compact bx by pad streams bank.bin output.csv calls|sensors rounds|seconds seed warmup_calls");
        std::string mode=argv[1],algorithm=argv[7],output=argv[8];
        if(mode!="micro"&&mode!="replay"&&mode!="replay_host"&&mode!="timeline"&&mode!="validate") throw std::invalid_argument("Unknown mode");
        rsb::Config c{std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),std::stoull(argv[6])}; c.validate();
        rsb::PipelineOptions o;
        if(algorithm=="shared") o.algorithm=rsb::Algorithm::shared;
        else if(algorithm=="sat64") o.algorithm=rsb::Algorithm::sat64;
        else if(algorithm!="direct") throw std::invalid_argument("Unknown algorithm");
        if(output=="compact") o.output=rsb::Output::compact;
        else if(output!="flags_cpu") throw std::invalid_argument("Unknown output");
        o.block_x=std::stoi(argv[9]); o.block_y=std::stoi(argv[10]); o.padding=std::stoi(argv[11]);
        int streams=std::stoi(argv[12]), load=std::stoi(argv[15]),warmup=std::stoi(argv[18]);
        double extent=std::stod(argv[16]);
        if((streams!=1&&streams!=2&&streams!=4)||load<1||!std::isfinite(extent)||extent<=0||warmup<3)
            throw std::invalid_argument("Invalid streams/load/duration/warmup");
        std::ifstream input(argv[13],std::ios::binary|std::ios::ate);
        if(!input) throw std::runtime_error("Cannot read bank");
        const auto bytes=input.tellg(); size_t n=size_t(c.height)*c.width;
        if(bytes<=0||size_t(bytes)%(2*n)) throw std::runtime_error("Bank size mismatch");
        input.seekg(0);
        std::vector<std::vector<uint16_t>> bank(size_t(bytes)/(2*n),std::vector<uint16_t>(n));
        std::vector<std::vector<uint32_t>> expected;
        for(auto& p:bank) { input.read(reinterpret_cast<char*>(p.data()),2*n); expected.push_back(rsb::reference_boxes(p,c).indices); }
        rsb::GpuClock clock;
        std::vector<std::unique_ptr<rsb::Pipeline>> slots;
        for(int i=0;i<streams;++i) slots.emplace_back(new rsb::Pipeline(c,o));
        auto resources=slots[0]->resources();
        // Gate this exact configuration and every immutable input before timing.
        for(size_t i=0;i<bank.size();++i) {
            auto diagnostic=o; diagnostic.diagnostic=true;
            auto actual=rsb::cuda_detect(bank[i],c,diagnostic), ref=rsb::reference_boxes(bank[i],c);
            if(actual.sums!=ref.sums||actual.flags!=ref.flags||actual.indices!=ref.indices)
                throw std::runtime_error("Configuration correctness gate failed");
        }
        for(auto& slot:slots) for(int i=0;i<warmup;++i) { slot->submit(bank[i%bank.size()]); while(!slot->poll()) {} slot->take(); }
        std::ofstream out(argv[14]); if(!out) throw std::runtime_error("Cannot write output");
        if(mode=="validate") {
            out<<"frame,candidates,mismatches\n";
            for(size_t frame=0;frame<expected.size();++frame) out<<frame<<','<<expected[frame].size()<<",0\n";
        } else if(mode=="micro") {
            if(streams!=1) throw std::invalid_argument("Microbenchmark uses one stream");
            out<<"round,calls,host_ms,h2d_ms,detection_ms,return_ms,candidates\n";
            for(int round=0;round<int(extent);++round) {
                double h2d=0,detect=0,ret=0; size_t count=0;
                double elapsed=0;
                for(int call=0;call<load;++call) {
                    size_t k=(round*size_t(load)+call)%bank.size();
                    auto begin=rsb::now_ns();
                    slots[0]->submit(bank[k]); while(!slots[0]->poll()) {}
                    auto result=slots[0]->take();
                    elapsed+=(rsb::now_ns()-begin)/1e6;
                    auto times=slots[0]->times(); h2d+=times.h2d_ms; detect+=times.detection_ms; ret+=times.return_ms;
                    count+=result.indices.size();
                }
                out<<round<<','<<load<<','<<elapsed/load<<','<<h2d/load<<','<<detect/load<<','<<ret/load<<','<<count<<'\n';
            }
        } else {
            if(mode=="timeline") for(auto& slot:slots) slot->set_timeline_origin(clock);
            std::vector<size_t> assigned(streams), frame_index(streams);
            std::vector<rsb::HostTimes> timing(size_t(std::ceil(std::max(extent,3.0)*20))*load);
            std::vector<rsb::StageTimes> gpu_times(timing.size());
            auto submit=[&](int slot,size_t frame){assigned[slot]=frame%bank.size();frame_index[slot]=frame; if(mode!="replay_host") slots[slot]->submit(bank[assigned[slot]]);};
            auto finish=[&](int slot){
                if(mode=="replay_host") return true;
                if(!slots[slot]->poll()) return false;
                auto result=slots[slot]->take();
                timing[frame_index[slot]]=slots[slot]->host_times();
                if(mode=="timeline") gpu_times[frame_index[slot]]=slots[slot]->times();
                // Validation above is outside timing; here take() completes Host list.
                return true;
            };
            auto warm=rsb::replay({load,streams,8,3,false},submit,finish);
            for(auto f:warm) if(std::string(f.status)=="failed") throw std::runtime_error("Replay warmup failed");
            std::fill(timing.begin(),timing.end(),rsb::HostTimes{});
            auto frames=rsb::replay({load,streams,8,extent,false},submit,finish);
            out<<"sensor_id,frame_id,slot,scheduled_ns,enqueued_ns,dequeued_ns,host_ready_ns,queue_depth,status,deadline_miss,pack_done_ns,submit_ns,count_observed_ns,gpu_start_ms,gpu_uploaded_ms,gpu_detected_ms,gpu_finished_ms\n";
            for(size_t i=0;i<frames.size();++i) { auto f=frames[i]; out<<f.sensor_id<<','<<f.frame_id<<','<<f.slot<<','<<f.scheduled_ns<<','<<f.enqueued_ns<<','<<f.dequeued_ns<<','<<f.host_ready_ns<<','<<f.queue_depth<<','<<f.status<<','<<(std::string(f.status)!="completed"||f.host_ready_ns-f.scheduled_ns>10000000)<<','<<timing[i].pack_done_ns<<','<<timing[i].submit_ns<<','<<timing[i].count_observed_ns<<','<<gpu_times[i].gpu_start_ms<<','<<gpu_times[i].gpu_uploaded_ms<<','<<gpu_times[i].gpu_detected_ms<<','<<gpu_times[i].gpu_finished_ms<<'\n'; }
        }
        std::ofstream resource_file(std::string(argv[14])+".resources.json");
        resource_file<<"{\"kernel\":\""<<(o.algorithm==rsb::Algorithm::sat64?"sat_query":"stencil")
          <<"\",\"registers\":"<<resources.registers<<",\"static_shared_bytes\":"<<resources.static_shared_bytes
          <<",\"dynamic_shared_bytes\":"<<resources.dynamic_shared_bytes<<",\"active_blocks_per_sm\":"<<resources.active_blocks_per_sm
          <<",\"device_bytes_per_slot\":"<<resources.device_bytes<<",\"pinned_bytes_per_slot\":"<<resources.pinned_bytes<<"}\n";
        for(size_t i=0;i<bank.size();++i) {
            slots[0]->submit(bank[i]);while(!slots[0]->poll()) {}
            if(slots[0]->take().indices!=expected[i]) throw std::runtime_error("Post-measurement mismatch");
        }
        if(!out) throw std::runtime_error("Output write failed");
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
