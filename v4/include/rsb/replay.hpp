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
    int sensor_id=0, frame_id=0, slot=-1, batch_id=-1, batch_size=0;
    long long scheduled_ns=0,enqueued_ns=0,dequeued_ns=0,batch_first_ns=0,batch_submit_ns=0,host_ready_ns=0;
    int queue_depth=0;
    const char* status="pending";
};
struct ReplayConfig {
    int sensors=1,slots=1,queue_frames=8; double duration_s=60; bool burst=false;
    int batch_frames=1; long long batch_wait_ns=1000000;
};
// submit and finish are called on the dispatcher thread. finish returns true only
// after the final Host candidate lists have been assembled. Producer never touches slots.
// A batch leaves when full, at the collection timeout, or when the cohort has ended.
inline std::vector<Frame> replay(ReplayConfig c,
        const std::function<void(int,const std::vector<size_t>&)>& submit,
        const std::function<bool(int)>& finish) {
    if(c.sensors<1||c.slots<1||c.queue_frames<1||c.duration_s<=0||c.batch_frames<1||c.batch_wait_ns<0)
        throw std::invalid_argument("Invalid replay configuration");
    const long long period=50000000, duration=static_cast<long long>(c.duration_s*1e9);
    if(duration/period*c.sensors>4000000) throw std::invalid_argument("Scheduled cohort exceeds the frame log budget");
    std::vector<Frame> frames;
    frames.reserve(size_t(duration/period+1)*c.sensors);
    for(int j=0;static_cast<long long>(j)*period<duration;++j)
        for(int m=0;m<c.sensors;++m) {
            long long at=j*period+(c.burst?0:m*period/c.sensors);
            if(at<duration) frames.push_back({m,j,-1,-1,0,at});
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
    std::vector<std::vector<size_t>> active(c.slots);
    std::vector<size_t> collecting; long long collect_start=0; int batches=0;
    bool failed=false;
    auto mark=[&](const std::vector<size_t>& group,const char* status) { for(auto i:group) frames[i].status=status; };
    try {
        for(;;) {
            int free_slot=-1;
            for(int slot=0;slot<c.slots;++slot) {
                if(!active[slot].empty()) {
                    try {
                        if(finish(slot)) {
                            const auto ready=now_ns();
                            for(auto i:active[slot]) { frames[i].host_ready_ns=ready; frames[i].status="completed"; }
                            active[slot].clear();
                        }
                    } catch(...) { mark(active[slot],"failed"); active[slot].clear(); failed=true; }
                }
                if(active[slot].empty()&&free_slot<0) free_slot=slot;
            }
            // Pulling only for a free slot keeps queue capacity independent of batching.
            bool drained=false;
            if(free_slot>=0&&!failed) {
                std::lock_guard<std::mutex> lock(mutex);
                while(!queue.empty()&&collecting.size()<size_t(c.batch_frames)) {
                    auto i=queue.front(); queue.pop_front();
                    if(collecting.empty()) collect_start=now_ns();
                    frames[i].dequeued_ns=now_ns(); frames[i].batch_first_ns=collect_start;
                    collecting.push_back(i);
                }
                drained=done&&queue.empty();
            }
            if(free_slot>=0&&!collecting.empty()&&(collecting.size()==size_t(c.batch_frames)||drained||now_ns()-collect_start>=c.batch_wait_ns)) {
                const auto at=now_ns();
                for(auto i:collecting) {
                    frames[i].slot=free_slot; frames[i].batch_id=batches;
                    frames[i].batch_size=collecting.size(); frames[i].batch_submit_ns=at;
                }
                ++batches;
                try { submit(free_slot,collecting); active[free_slot]=collecting; }
                catch(...) { mark(collecting,"failed"); failed=true; }
                collecting.clear();
            }
            bool idle=std::all_of(active.begin(),active.end(),[](const std::vector<size_t>& x){return x.empty();})&&collecting.empty();
            std::unique_lock<std::mutex> lock(mutex);
            if(failed) { for(auto i:queue) frames[i].status="failed"; queue.clear(); mark(collecting,"failed"); collecting.clear(); }
            if(done&&queue.empty()&&idle) break;
            if(now_ns()>start+duration+1000000000LL) {
                // Watchdog: a slot may hold work, so settle it before its owner reuses the slot.
                failed=true; lock.unlock();
                { std::lock_guard<std::mutex> guard(mutex); for(auto i:queue) frames[i].status="failed"; queue.clear(); }
                mark(collecting,"failed"); collecting.clear();
                const auto limit=now_ns()+10000000000LL;
                for(int slot=0;slot<c.slots;++slot) {
                    if(active[slot].empty()) continue;
                    mark(active[slot],"failed");
                    while(!finish(slot)) if(now_ns()>limit) throw std::runtime_error("Device work did not finish after watchdog");
                    active[slot].clear();
                }
                { std::unique_lock<std::mutex> guard(mutex); cv.wait(guard,[&]{return done;}); }
                for(auto& f:frames) if(std::string(f.status)=="pending") f.status="failed";
                break;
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
