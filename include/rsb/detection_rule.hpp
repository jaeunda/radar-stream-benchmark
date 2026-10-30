#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define RSB_HD __host__ __device__
#else
#define RSB_HD
#endif
namespace rsb {
RSB_HD inline bool detect_quantized(std::uint16_t cut, std::uint32_t sum,
                                    std::uint64_t coefficient) {
    return (std::uint64_t(cut) << 32) > coefficient * std::uint64_t(sum);
}
}
#undef RSB_HD
