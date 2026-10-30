#include "rsb/replay.hpp"
#include <iostream>
#include <map>
int main() {
    for(bool burst:{false,true}) {
        rsb::ReplayConfig c{4,2,8,0.1,burst};
        std::vector<bool> owned(2,false);
        auto frames=rsb::replay(c,[&](int slot,const std::vector<size_t>&){
            if(owned[slot]) throw std::runtime_error("Slot overwrite"); owned[slot]=true;
        },[&](int slot){owned[slot]=false;return true;});
        if(frames.size()!=8) return 1;
        for(auto f:frames) {
            if(std::string(f.status)!="completed"||f.host_ready_ns<f.dequeued_ns||f.dequeued_ns<f.enqueued_ns||f.enqueued_ns<f.scheduled_ns) return 2;
            auto expected=f.frame_id*50000000LL+(burst?0:f.sensor_id*50000000LL/4);
            if(f.scheduled_ns-frames.front().scheduled_ns!=expected) return 3;
        }
    }
    long long ready=0;
    auto frames=rsb::replay({100,1,8,0.05,true},[&](int,const std::vector<size_t>&){ready=rsb::now_ns()+20000000;},
        [&](int){return rsb::now_ns()>=ready;});
    int dropped=0,completed=0;
    for(auto f:frames) { dropped+=std::string(f.status)=="dropped"; completed+=std::string(f.status)=="completed"; }
    if(frames.size()!=100||dropped==0||dropped+completed!=100) return 4;
    // A full batch leaves at once; a lone arrival leaves at the collection timeout.
    frames=rsb::replay({8,1,8,0.1,true,4,1000000},[&](int,const std::vector<size_t>&){},[&](int){return true;});
    std::map<int,int> sizes;
    for(auto& f:frames) { if(std::string(f.status)!="completed") return 5; sizes[f.batch_id]=f.batch_size; if(f.batch_first_ns>f.batch_submit_ns) return 6; }
    if(sizes.size()!=4) return 7;
    for(auto& s:sizes) if(s.second!=4) return 8;
    frames=rsb::replay({1,1,8,0.11,false,4,1000000},[&](int,const std::vector<size_t>&){},[&](int){return true;});
    for(size_t i=0;i<frames.size();++i) {
        if(frames[i].batch_size!=1) return 9;
        // The cohort's last frame leaves early; nothing further can join its batch.
        if(i+1<frames.size()&&frames[i].batch_submit_ns-frames[i].batch_first_ns<1000000) return 10;
    }
    // A cohort ending mid-collection still sends its partial batch and accounts every frame.
    frames=rsb::replay({3,1,8,0.05,true,8,1000000000},[&](int,const std::vector<size_t>&){},[&](int){return true;});
    for(auto& f:frames) if(std::string(f.status)!="completed"||f.batch_size!=3) return 11;
    // Watchdog: a slow slot is settled before replay returns, so its owner can reuse it.
    long long release=0; bool owned=false;
    frames=rsb::replay({1,1,8,0.05},[&](int,const std::vector<size_t>&){owned=true;release=rsb::now_ns()+1300000000LL;},
        [&](int){ if(rsb::now_ns()<release) return false; owned=false; return true; });
    if(owned) return 12;
    int failed=0; for(auto& f:frames) failed+=std::string(f.status)=="failed";
    if(failed!=int(frames.size())) return 13;
    std::cout<<"Replay schedule, slot lifetime, overflow, batches and watchdog passed\n";
}
