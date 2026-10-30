#include "rsb/synthetic.hpp"
#include "rsb/errors.hpp"
#include <cmath>
#include <fstream>
namespace rsb {
Noise::Noise(std::initializer_list<std::uint64_t> seed) {
    std::vector<std::uint32_t> words;
    for(auto s:seed) { words.push_back(std::uint32_t(s)); words.push_back(std::uint32_t(s>>32)); }
    std::seed_seq sequence(words.begin(),words.end()); engine.seed(sequence);
}
double Noise::normal() {
    if(has_spare) { has_spare=false; return spare; }
    const double u=((engine()>>11)+.5)/9007199254740992.0, v=((engine()>>11)+.5)/9007199254740992.0;
    const double radius=std::sqrt(-2*std::log(u)), angle=2*3.14159265358979323846*v;
    spare=radius*std::sin(angle); has_spare=true;
    return radius*std::cos(angle);
}
std::uint64_t coefficient(double pfa,int n) {
    return std::uint64_t(std::floor(std::expm1(-std::log(pfa)/n)*4294967296.0+.5));
}
std::vector<Target> default_targets(int s) {
    return {{s/4,s/4,10},{s/4,3*s/4,15},{3*s/4,s/4,20},{3*s/4,3*s/4,25}};
}
std::vector<double> power_frame(Noise& noise,int h,int w,const std::vector<Target>& targets,int step,double mean) {
    std::vector<double> re(size_t(h)*w),im(re.size());
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        const double scale=std::sqrt((step>=0&&x>=step?mean:1.)/2);
        re[size_t(y)*w+x]=noise.normal()*scale; im[size_t(y)*w+x]=noise.normal()*scale;
    }
    for(auto& t:targets) re[size_t(t.y)*w+t.x]+=std::sqrt(std::pow(10.,t.snr_db/10));
    std::vector<double> power(re.size());
    for(size_t i=0;i<power.size();++i) power[i]=re[i]*re[i]+im[i]*im[i];
    return power;
}
std::vector<std::uint16_t> quantize(const std::vector<double>& power,std::uint64_t& clipped) {
    std::vector<std::uint16_t> q(power.size());
    for(size_t i=0;i<q.size();++i) {
        if(!std::isfinite(power[i])||power[i]<0) throw ConfigError("Power must be finite and non-negative");
        const double v=std::floor(128*power[i]+.5);
        if(v>65535) { ++clipped; q[i]=65535; } else q[i]=std::uint16_t(v);
    }
    return q;
}
std::uint64_t fnv64(const std::uint16_t* data,size_t count) {
    std::uint64_t h=14695981039346656037ULL;
    for(size_t i=0;i<count;++i) { h=(h^(data[i]&255))*1099511628211ULL; h=(h^(data[i]>>8))*1099511628211ULL; }
    return h;
}
// FP64 reference; deliberately separate from the integer path it is compared with.
std::vector<std::uint8_t> continuous_flags(const std::vector<double>& p,const Config& c,double pfa) {
    const int h=c.height,w=c.width,r=c.radius(),g=c.guard;
    std::vector<double> s(size_t(h+1)*(w+1),0.);
    auto at=[&](int y,int x)->double& { return s[size_t(y)*(w+1)+x]; };
    for(int y=0;y<h;++y) { double run=0; for(int x=0;x<w;++x) { run+=p[size_t(y)*w+x]; at(y+1,x+1)=at(y,x+1)+run; } }
    auto box=[&](int y,int x,int b) { return (at(y+b+1,x+b+1)-at(y-b,x+b+1))-(at(y+b+1,x-b)-at(y-b,x-b)); };
    const double factor=std::expm1(-std::log(pfa)/c.training_cells());
    std::vector<std::uint8_t> flags(p.size(),0);
    for(int y=r;y<h-r;++y) for(int x=r;x<w-r;++x) flags[size_t(y)*w+x]=p[size_t(y)*w+x]>factor*(box(y,x,r)-box(y,x,g));
    return flags;
}
std::uint64_t write_bank(const std::string& path,int size,std::uint64_t seed,int frames) {
    std::ofstream out(path,std::ios::binary); if(!out) throw WriteError("Cannot write "+path);
    std::uint64_t clipped=0; auto targets=default_targets(size);
    for(int f=0;f<frames;++f) {
        Noise noise{seed,std::uint64_t(f)};
        auto q=quantize(power_frame(noise,size,size,targets),clipped);
        out.write(reinterpret_cast<const char*>(q.data()),q.size()*2);
    }
    out.close(); if(!out) throw WriteError("Bank write failed "+path);
    return clipped;
}
}
