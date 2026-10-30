#include "rsb/types.hpp"
#include "rsb/detection_rule.hpp"
#include "detection_cases.hpp"
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
void require(bool ok) { if (!ok) throw std::runtime_error("Reference check failed"); }
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
}
int main() {
    try {
        for (const auto& test : rsb_test::detection_cases())
            rsb_test::check_expected(test, rsb::reference(test.power, test.config));
        std::mt19937 rng(42);
        for(auto dims:{std::pair<int,int>{65,97},{257,259}}) for(int g:{0,1,2}) for(int t:{1,4,8,16}) {
            rsb::Config cfg{dims.first,dims.second,g,t,283684733};
            std::vector<uint16_t> input(cfg.height*cfg.width);
            for(auto& x:input) x=rng()%65536;
            auto direct=rsb::reference(input,cfg),boxes=rsb::reference_boxes(input,cfg);
            require(direct.sums==boxes.sums&&direct.flags==boxes.flags&&direct.indices==boxes.indices);
        }
        const auto unit = std::uint64_t(1) << 32;
        require(!rsb::detect_quantized(16, 16, unit));
        require(rsb::detect_quantized(17, 16, unit));
        require(!rsb::detect_quantized(15, 16, unit));
        rsb::Config c{7, 7, 1, 1, unit};
        std::vector<std::uint16_t> p(49, 1);
        auto d = rsb::reference(p, c);
        require(c.training_cells() == 16 && d.sums[24] == 16 && d.indices.empty());
        p[24] = 17;
        d = rsb::reference(p, c);
        require(d.indices == std::vector<std::uint32_t>{24});
        for (const auto dims : {std::pair<int,int>{65,97}, {257,259}, {39,41}}) {
            c = {dims.first, dims.second, 2, 16, unit};
            p.assign(c.height * c.width, 65535);
            d = rsb::reference(p, c);
            require(d.indices.empty());
            for (int y = 0; y < c.height; ++y)
                for (int x = 0; x < c.width; ++x) {
                    bool valid = y >= 18 && y < c.height-18 && x >= 18 && x < c.width-18;
                    require(d.sums[y*c.width+x] == (valid ? 88079040u : 0u));
                }
        }
        p.assign(c.height*c.width, 0);
        require(rsb::reference(p,c).indices.empty());
        p[18*c.width+18] = 1;
        p[c.width-1] = 65535;
        require(rsb::reference(p,c).indices == std::vector<std::uint32_t>{std::uint32_t(18*c.width+18)});
        rejects([&]{ auto bad = c; bad.coefficient = std::numeric_limits<std::uint64_t>::max(); bad.validate(); });
        rejects([&]{ auto bad = c; bad.height = 1; bad.validate(); });
        rejects([&]{ rsb::reference({},c); });
        std::cout << "Reference contracts passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
