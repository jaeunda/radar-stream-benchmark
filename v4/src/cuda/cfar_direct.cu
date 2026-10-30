#include "rsb/types.hpp"
#include "rsb/detection_rule.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
namespace rsb {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&data), n*sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
__global__ void direct(const std::uint16_t* p, std::uint32_t* sums,
                       std::uint8_t* flags, int h, int w, int g, int r, std::uint64_t a) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int i = y*w+x;
    sums[i] = 0;
    flags[i] = 0;
    if (x < r || x >= w-r || y < r || y >= h-r) return;
    std::uint32_t sum = 0;
    for (int yy = y-r; yy <= y+r; ++yy)
        for (int xx = x-r; xx <= x+r; ++xx)
            if (yy < y-g || yy > y+g || xx < x-g || xx > x+g) sum += p[yy*w+xx];
    sums[i] = sum;
    flags[i] = detect_quantized(p[i], sum, a);
}
}
Detection cuda_direct(const std::vector<std::uint16_t>& power, const Config& c) {
    c.validate();
    const auto n = std::size_t(c.height)*c.width;
    if (power.size() != n) throw std::invalid_argument("Input size mismatch");
    Buffer<std::uint16_t> input(n);
    Buffer<std::uint32_t> sums(n);
    Buffer<std::uint8_t> flags(n);
    check(cudaMemcpy(input.data, power.data(), n*sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    direct<<<dim3((c.width+15)/16,(c.height+15)/16),dim3(16,16)>>>(
        input.data, sums.data, flags.data, c.height, c.width, c.guard, c.radius(), c.coefficient);
    check(cudaGetLastError());
    Detection out{std::vector<std::uint32_t>(n),std::vector<std::uint8_t>(n),{}};
    check(cudaMemcpy(out.sums.data(), sums.data, n*sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(out.flags.data(), flags.data, n, cudaMemcpyDeviceToHost));
    for (std::uint32_t i = 0; i < n; ++i) if (out.flags[i]) out.indices.push_back(i);
    return out;
}
}
