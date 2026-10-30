#pragma once
#include "rsb/types.hpp"
#include <cstdint>
#include <random>
#include <string>
#include <vector>
namespace rsb {
struct Target { int y=0, x=0; double snr_db=0; };
// mt19937_64 and seed_seq are fully specified, and the normal transform is ours, so
// a seed reproduces bytes across standard libraries. Bank hashes remain the identity.
class Noise {
public:
    explicit Noise(std::initializer_list<std::uint64_t> seed);
    double normal();
private:
    std::mt19937_64 engine; double spare=0; bool has_spare=false;
};
std::uint64_t coefficient(double pfa,int training_cells);
std::vector<Target> default_targets(int size);
// Exponential power noise times a local mean, with point targets added in amplitude.
std::vector<double> power_frame(Noise&,int height,int width,const std::vector<Target>&,int step_column=-1,double step_mean=1);
std::vector<std::uint16_t> quantize(const std::vector<double>& power,std::uint64_t& clipped);
std::uint64_t fnv64(const std::uint16_t* data,std::size_t count);
std::vector<std::uint8_t> continuous_flags(const std::vector<double>& power,const Config&,double pfa);
std::uint64_t write_bank(const std::string& path,int size,std::uint64_t seed,int frames);
int run_function(const std::string& out,int frames,std::uint64_t seed,int keep);
}
