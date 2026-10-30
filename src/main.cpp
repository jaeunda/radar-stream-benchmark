#include "rsb/types.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
// Reference interface; experiment commands exist when a backend is built.
#ifdef RSB_HAS_BACKEND
int run_experiment(int argc, char** argv);
#endif
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "radar_bench reference HEIGHT WIDTH GUARD TRAINING A INPUT.bin OUTPUT.csv\n"
                  << "radar_bench env|generate|validate|function|bench|replay|replay-check|capacity --key value ...\n";
        return 0;
    }
#ifdef RSB_HAS_BACKEND
    if (argc >= 2 && std::string(argv[1]) != "reference") return run_experiment(argc, argv);
#endif
    if (argc != 9 || std::string(argv[1]) != "reference") {
        std::cerr << "Unsupported command; use --help.\n";
        return 2;
    }
    try {
        auto number = [](const char* s) {
            const std::string value(s);
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("Expected unsigned integer");
            return std::stoull(value);
        };
        auto dimension = [&](const char* s) {
            const auto n = number(s);
            if (n > 1024) throw std::invalid_argument("Dimension out of range");
            return static_cast<int>(n);
        };
        rsb::Config c{dimension(argv[2]), dimension(argv[3]), dimension(argv[4]),
                      dimension(argv[5]), number(argv[6])};
        c.validate();
        std::ifstream input(argv[7], std::ios::binary);
        if (!input) throw std::invalid_argument("Cannot read input");
        std::vector<std::uint16_t> power(std::size_t(c.height) * c.width);
        for (auto& v : power) {
            unsigned char bytes[2];
            if (!input.read(reinterpret_cast<char*>(bytes), 2))
                throw std::invalid_argument("Truncated input");
            v = std::uint16_t(bytes[0]) | (std::uint16_t(bytes[1]) << 8);
        }
        if (input.peek() != EOF) throw std::invalid_argument("Trailing input bytes");
        const auto result = rsb::reference(power, c);
        std::ofstream output(argv[8]);
        output << "index,training_sum,flag\n";
        for (std::size_t i = 0; i < power.size(); ++i)
            output << i << ',' << result.sums[i] << ',' << int(result.flags[i]) << '\n';
        output.close();
        if (!output) return 5;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
