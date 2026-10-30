#pragma once
#include <cstdint>
#include <vector>
namespace rsb {
struct Config {
    int height = 256, width = 256, guard = 2, training = 4;
    std::uint64_t coefficient = 0;
    int radius() const { return guard + training; }
    int training_cells() const {
        const int outer = 2 * radius() + 1, inner = 2 * guard + 1;
        return outer * outer - inner * inner;
    }
    void validate() const;
};
struct Detection {
    std::vector<std::uint32_t> sums;
    std::vector<std::uint8_t> flags;
    std::vector<std::uint32_t> indices;
};
Detection reference(const std::vector<std::uint16_t>& power, const Config& config);
Detection reference_boxes(const std::vector<std::uint16_t>& power, const Config& config);
Detection cuda_direct(const std::vector<std::uint16_t>& power, const Config& config);
}
