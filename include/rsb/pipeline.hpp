#pragma once
#include "rsb/types.hpp"
#include <memory>
#include <string>
namespace rsb {
enum class Algorithm { direct, shared, sat64, sat32 };
enum class Output { flags_cpu, compact };
struct PipelineOptions {
    Algorithm algorithm = Algorithm::direct;
    Output output = Output::flags_cpu;
    int block_x = 16, block_y = 16, padding = 0;
    bool diagnostic = false; // Copy sums/flags only for correctness validation.
    int batch_frames = 1;    // Frames sharing one H2D/D2H; 1 is the primary contract.
    bool stage_events = false; // Separate diagnostic SAT stage intervals.
};
struct HostTimes { long long pack_done_ns=0, submit_ns=0, count_observed_ns=0; };
struct StageTimes {
    float h2d_ms=0, detection_ms=0, return_ms=0, compact_ms=0, count_d2h_ms=0, list_d2h_ms=0;
    float sat_rows_ms=0, sat_transpose_ms=0, sat_scan_ms=0, sat_query_ms=0;
    float gpu_start_ms=0, gpu_uploaded_ms=0, gpu_detected_ms=0, gpu_finished_ms=0;
};
struct Resources {
    int registers=0, static_shared_bytes=0, dynamic_shared_bytes=0, active_blocks_per_sm=0;
    std::size_t device_bytes=0,pinned_bytes=0;
};
class GpuClock {
public:
    GpuClock();
    ~GpuClock();
    GpuClock(const GpuClock&)=delete;
    GpuClock& operator=(const GpuClock&)=delete;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend class Pipeline;
};
// One instance owns one non-default stream and all of its pinned/device storage.
// submit -> poll (possibly multiple times) -> take; never reuse before take.
class Pipeline {
public:
    Pipeline(Config, PipelineOptions = {});
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    void submit(const std::vector<std::uint16_t>&);
    void submit_batch(const std::vector<const std::vector<std::uint16_t>*>&); // 1..batch_frames.
    void prepare_flags(const std::vector<std::uint8_t>&); // Output-only microbenchmark setup.
    void submit_return();
    bool poll();
    Detection take();
    std::vector<Detection> take_batch();
    StageTimes times() const;
    HostTimes host_times() const;
    Resources resources() const;
    void set_timeline_origin(const GpuClock&); // Clock must outlive pipeline; diagnostics only.
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
void cuda_validate_primitives(); // Exact prefix offsets and transposed SAT coordinates.
Detection cuda_detect(const std::vector<std::uint16_t>&, const Config&, PipelineOptions);
std::string environment_json(); // Backend identity and device limits, as one JSON object.
}
