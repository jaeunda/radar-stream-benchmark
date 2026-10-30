#include "rsb/synthetic.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
void require(bool ok,const char* what) { if(!ok) throw std::runtime_error(what); }
int main() {
    try {
        require(rsb::coefficient(1e-4,144)==283684733,"Operating coefficient");
        rsb::Noise a{7,1},b{7,1},c{7,2};
        for(int i=0;i<1000;++i) { double x=a.normal(),y=b.normal(); require(x==y,"Seed must repeat"); require(x!=c.normal(),"Seeds must differ"); }
        // Unit-mean exponential power: the sample mean and upper tail match the model.
        rsb::Noise noise{20261030}; auto power=rsb::power_frame(noise,512,512,{});
        double mean=0; size_t tail=0; for(double p:power) { mean+=p; tail+=p>std::log(100.); }
        mean/=power.size(); require(std::abs(mean-1)<.01,"Mean power");
        require(std::abs(double(tail)/power.size()-.01)<.001,"Exponential tail");
        // The target adds in amplitude; SNR 40 dB dominates one exact bin.
        rsb::Noise lit{1}; auto one=rsb::power_frame(lit,32,32,{{8,9,40}}); require(one[8*32+9]>5000&&one[0]<100,"Target amplitude");
        // The step multiplies mean power to the right of its column only.
        rsb::Noise stepped{2}; auto step=rsb::power_frame(stepped,256,256,{},128,10);
        double low=0,high=0; for(int y=0;y<256;++y) for(int x=0;x<256;++x) (x<128?low:high)+=step[y*256+x];
        require(high/low>8&&high/low<12,"Background step");
        std::uint64_t clipped=0; auto q=rsb::quantize({0,.5/128,1.49/128,1,600},clipped);
        require(q[0]==0&&q[1]==1&&q[2]==1&&q[3]==128&&q[4]==65535&&clipped==1,"Quantization rule");
        std::cout<<"Synthetic input contracts passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
