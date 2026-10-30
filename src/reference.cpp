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
// Independent O(HW) rolling box oracle for immutable benchmark banks. Both
// horizontal and vertical windows are accumulated in uint64 before subtraction.
Detection reference_boxes(const std::vector<std::uint16_t>& power,const Config& c) {
    c.validate();size_t n=size_t(c.height)*c.width;
    if(power.size()!=n) throw std::invalid_argument("Input size mismatch");
    auto boxes=[&](int radius) {
        std::vector<uint64_t> horizontal(n),result(n);
        for(int y=0;y<c.height;++y) {
            uint64_t sum=0;
            for(int x=0;x<c.width;++x) {
                sum+=power[y*c.width+x];
                if(x>=2*radius+1) sum-=power[y*c.width+x-2*radius-1];
                if(x>=2*radius) horizontal[y*c.width+x-radius]=sum;
            }
        }
        for(int x=radius;x<c.width-radius;++x) {
            uint64_t sum=0;
            for(int y=0;y<c.height;++y) {
                sum+=horizontal[y*c.width+x];
                if(y>=2*radius+1) sum-=horizontal[(y-2*radius-1)*c.width+x];
                if(y>=2*radius) result[(y-radius)*c.width+x]=sum;
            }
        }
        return result;
    };
    auto outer=boxes(c.radius()),inner=boxes(c.guard);
    Detection out{std::vector<uint32_t>(n),std::vector<uint8_t>(n),{}};
    for(int y=c.radius();y<c.height-c.radius();++y) for(int x=c.radius();x<c.width-c.radius();++x) {
        uint32_t i=y*c.width+x;out.sums[i]=uint32_t(outer[i]-inner[i]);
        out.flags[i]=detect_quantized(power[i],out.sums[i],c.coefficient);
        if(out.flags[i]) out.indices.push_back(i);
    }
    return out;
}

}
