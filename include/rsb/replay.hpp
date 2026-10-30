#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace rsb {
inline long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Frame {
    int sensor_id=0, frame_id=0, slot=-1;
    long long scheduled_ns=0,enqueued_ns=0,dequeued_ns=0,host_ready_ns=0;
    int queue_depth=0;
    const char* status="pending";
};
struct ReplayConfig { int sensors=1,slots=1,queue_frames=8; double duration_s=60; bool burst=false; };
// submit and finish are called on the dispatcher thread. finish returns true only
// after the final Host candidate list has been assembled. Producer never touches slots.
inline std::vector<Frame> replay(ReplayConfig c,
        const std::function<void(int,size_t)>& submit,
        const std::function<bool(int)>& finish) {
    if(c.sensors<1||c.slots<1||c.queue_frames<1||c.duration_s<=0)
        throw std::invalid_argument("Invalid replay configuration");
    const long long period=50000000, duration=static_cast<long long>(c.duration_s*1e9);
    std::vector<Frame> frames;
    for(int j=0;static_cast<long long>(j)*period<duration;++j)
        for(int m=0;m<c.sensors;++m) {
            long long at=j*period+(c.burst?0:m*period/c.sensors);
            if(at<duration) frames.push_back({m,j,-1,at});
        }
    const auto start=now_ns()+20000000;
    for(auto& f:frames) f.scheduled_ns+=start;
    std::mutex mutex; std::condition_variable cv; std::deque<size_t> queue;
    bool done=false; std::exception_ptr producer_error;
    std::thread producer([&] {
        try {
            for(size_t i=0;i<frames.size();++i) {
                std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(frames[i].scheduled_ns)));
                std::lock_guard<std::mutex> lock(mutex);
                if(queue.size()==size_t(c.queue_frames)) {
                    frames[queue.front()].status="dropped"; queue.pop_front();
                }
                frames[i].enqueued_ns=now_ns(); queue.push_back(i);
                frames[i].queue_depth=queue.size(); cv.notify_one();
            }
        } catch(...) { producer_error=std::current_exception(); }
        std::lock_guard<std::mutex> lock(mutex); done=true; cv.notify_one();
    });
    std::vector<long long> active(c.slots,-1);
    bool failed=false;
    try {
        for(;;) {
            for(int slot=0;slot<c.slots;++slot) {
                if(active[slot]>=0) {
                    auto& f=frames[active[slot]];
                    try {
                        if(finish(slot)) { f.host_ready_ns=now_ns(); f.status="completed"; active[slot]=-1; }
                    } catch(...) { f.status="failed"; active[slot]=-1; failed=true; }
                }
                if(active[slot]<0&&!failed) {
                    size_t idx=0; bool found=false;
                    { std::lock_guard<std::mutex> lock(mutex);
                      if(!queue.empty()) { idx=queue.front(); queue.pop_front(); found=true; } }
                    if(found) {
                        auto& f=frames[idx]; f.slot=slot; f.dequeued_ns=now_ns();
                        try { submit(slot,idx); active[slot]=idx; }
                        catch(...) { f.status="failed"; failed=true; }
                    }
                }
            }
            bool idle=std::all_of(active.begin(),active.end(),[](long long x){return x<0;});
            std::unique_lock<std::mutex> lock(mutex);
            if(failed) { for(auto i:queue) frames[i].status="failed"; queue.clear(); }
            if(done&&queue.empty()&&idle) break;
            if(now_ns()>start+duration+1000000000LL) {
                for(auto& f:frames) if(std::string(f.status)=="pending") f.status="failed";
                failed=true; break;
            }
            if(idle&&queue.empty()) cv.wait_for(lock,std::chrono::microseconds(100));
            else { lock.unlock(); std::this_thread::yield(); }
        }
    } catch(...) { producer.join(); throw; }
    producer.join();
    if(producer_error) std::rethrow_exception(producer_error);
    return frames;
}
}
