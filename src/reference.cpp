#include "rsb/types.hpp"
#include "rsb/detection_rule.hpp"
#include <limits>
#include <stdexcept>
namespace rsb {
void Config::validate() const {
    if (height < 1 || height > 1024 || width < 1 || width > 1024 ||
        guard < 0 || guard > 2 || training < 1 || training > 16)
        throw std::invalid_argument("Unsupported dimensions or window");
    if (height <= 2 * radius() || width <= 2 * radius())
        throw std::invalid_argument("Window has no valid CUT");
    const auto max_sum = std::uint64_t(training_cells()) * 65535;
    if (!coefficient || coefficient > std::numeric_limits<std::uint64_t>::max() / max_sum)
        throw std::invalid_argument("Coefficient is zero or may overflow uint64");
}
Detection reference(const std::vector<std::uint16_t>& power, const Config& c) {
    c.validate();
    const auto size = std::size_t(c.height) * c.width;
    if (power.size() != size) throw std::invalid_argument("Input size mismatch");
    Detection out{std::vector<std::uint32_t>(size), std::vector<std::uint8_t>(size), {}};
    const int r = c.radius();
    for (int y = r; y < c.height - r; ++y) {
        for (int x = r; x < c.width - r; ++x) {
            std::uint32_t sum = 0;
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx)
                    if (dy < -c.guard || dy > c.guard || dx < -c.guard || dx > c.guard)
                        sum += power[(y + dy) * c.width + x + dx];
            const auto i = std::uint32_t(y * c.width + x);
            out.sums[i] = sum;
            out.flags[i] = detect_quantized(power[i], sum, c.coefficient);
            if (out.flags[i]) out.indices.push_back(i);
        }
    }
    return out;
}
}
