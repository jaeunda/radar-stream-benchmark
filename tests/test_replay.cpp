#include "rsb/replay.hpp"
#include <iostream>
int main() {
    for(bool burst:{false,true}) {
        rsb::ReplayConfig c{4,2,8,0.1,burst};
        std::vector<bool> owned(2,false);
        auto frames=rsb::replay(c,[&](int slot,size_t){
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
    auto frames=rsb::replay({100,1,8,0.05,true},[&](int,size_t){ready=rsb::now_ns()+20000000;},
        [&](int){return rsb::now_ns()>=ready;});
    int dropped=0,completed=0;
    for(auto f:frames) { dropped+=std::string(f.status)=="dropped"; completed+=std::string(f.status)=="completed"; }
    if(frames.size()!=100||dropped==0||dropped+completed!=100) return 4;
    std::cout<<"Replay schedule, slot lifetime, overflow and cohort accounting passed\n";
}
