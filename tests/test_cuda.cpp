#include "rsb/types.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
int main() {
    try {
        std::mt19937 random(42);
        for (const auto dims : {std::pair<int,int>{7,7}, {65,97}, {257,259}}) {
            for (int t : {1,4,8,16}) {
                rsb::Config c{dims.first,dims.second,1,t, std::uint64_t(1)<<32};
                if (c.height <= 2*c.radius()) continue;
                for (int kind = 0; kind < 4; ++kind) {
                    std::vector<std::uint16_t> p(c.height*c.width);
                    for (auto& v : p) v = kind == 0 ? 0 : kind == 1 ? 65535 : kind == 2 ? 1 : random()%65536;
                    const auto cpu = rsb::reference(p,c), gpu = rsb::cuda_direct(p,c);
                    if (cpu.sums != gpu.sums || cpu.flags != gpu.flags || cpu.indices != gpu.indices)
                        throw std::runtime_error("CPU/CUDA mismatch");
                }
            }
        }
        std::cout << "CUDA Direct contracts passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
