#include "rsb/pipeline.hpp"
#include "rsb/replay.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
int main(int argc,char** argv) {
    try {
        if(argc!=9) throw std::invalid_argument("Usage: radar_return size density random|clustered flags_cpu|compact calls rounds seed output.csv");
        int size=std::stoi(argv[1]),calls=std::stoi(argv[5]),rounds=std::stoi(argv[6]);
        double density=std::stod(argv[2]); std::string layout=argv[3],output=argv[4];
        if(size<16||size>1024||!std::isfinite(density)||density<0||density>1||calls<1||rounds<1||
           (layout!="random"&&layout!="clustered")||(output!="flags_cpu"&&output!="compact"))
            throw std::invalid_argument("Invalid return benchmark configuration");
        size_t n=size_t(size)*size,requested=size_t(std::floor(density*n+.5));
        std::vector<uint32_t> positions;
        for(int y=6;y<size-6;++y) for(int x=6;x<size-6;++x) positions.push_back(y*size+x);
        size_t k=std::min(requested,positions.size());
        if(layout=="clustered") std::stable_sort(positions.begin(),positions.end(),[&](uint32_t a,uint32_t b) {
            auto distance=[&](uint32_t i){return std::max(std::abs(int(i/size)-size/2),std::abs(int(i%size)-size/2));};
            return distance(a)<distance(b);
        });
        std::mt19937 rng(std::stoul(argv[7]));
        if(layout=="random") std::shuffle(positions.begin(),positions.end(),rng);
        std::vector<uint8_t> flags(n,0); for(size_t i=0;i<k;++i) flags[positions[i]]=1;
        std::vector<uint32_t> expected; for(uint32_t i=0;i<n;++i) if(flags[i]) expected.push_back(i);
        rsb::PipelineOptions o; o.output=output=="compact"?rsb::Output::compact:rsb::Output::flags_cpu;
        rsb::Pipeline pipeline({size,size,2,4,283684733},o); pipeline.prepare_flags(flags);
        for(int i=0;i<3;++i) { pipeline.submit_return();while(!pipeline.poll()) {} if(pipeline.take().indices!=expected) throw std::runtime_error("Artificial list mismatch"); }
        std::ofstream out(argv[8]); if(!out) throw std::runtime_error("Cannot write output");
        out<<"round,calls,host_ms,return_ms,candidates,bytes,requested_density,actual_density,saturated\n";
        for(int r=0;r<rounds;++r) {
            double gpu=0,elapsed=0;
            for(int i=0;i<calls;++i) { auto start=rsb::now_ns();pipeline.submit_return();while(!pipeline.poll()) {} pipeline.take();elapsed+=(rsb::now_ns()-start)/1e6;gpu+=pipeline.times().return_ms; }
            out<<r<<','<<calls<<','<<elapsed/calls<<','<<gpu/calls<<','<<k<<','<<(output=="compact"?4+4*k:n)<<','<<density<<','<<double(k)/n<<','<<(requested>positions.size())<<'\n';
        }
        pipeline.submit_return(); while(!pipeline.poll()) {}
        if(pipeline.take().indices!=expected) throw std::runtime_error("Post-timing list mismatch");
        if(!out) throw std::runtime_error("Output write failed");
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
