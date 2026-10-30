// E1/E2: independent frames evaluated on the continuous and integer contracts and on
// every device path. Statistics belong to the Python summary; this writes raw counts.
#include "rsb/errors.hpp"
#include "rsb/pipeline.hpp"
#include "rsb/synthetic.hpp"
#include <algorithm>
#include <fstream>
#include <string>
namespace rsb {
namespace {
const int size=256;
struct Condition { std::string name,suite; int training; double pfa; std::vector<Target> targets; bool step=false; };
std::vector<Condition> conditions() {
    std::vector<Condition> c;
    for(int t:{1,4,8,16}) for(double p:{1e-3,1e-4}) c.push_back({"pfa-t"+std::to_string(t)+(p==1e-3?"-0.001":"-0.0001"),"pfa",t,p,{}});
    for(int s:{0,5,10,15,20,25}) c.push_back({"pd-snr"+std::to_string(s),"pd",4,1e-4,{{128,128,double(s)}}});
    c.push_back({"multi-isolated","multi",4,1e-4,{{64,64,10},{64,192,15},{192,64,20},{192,192,25}}});
    c.push_back({"near-training","near",4,1e-4,{{128,128,20},{128,132,20}}}); // Second target in the training ring.
    c.push_back({"near-guard","near",4,1e-4,{{128,128,20},{128,130,20}}});    // Second target inside the guard.
    c.push_back({"border-excluded","border",4,1e-4,{{5,128,25}}});            // Outside the valid CUT region.
    c.push_back({"hetero-step","hetero",4,1e-4,{},true});
    c.push_back({"hetero-target","hetero",4,1e-4,{{128,124,15}},true});
    return c;
}
template<class T> void save(const std::string& path,const std::vector<T>& v) {
    std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    if(!f) throw WriteError("Cannot write "+path);
}
size_t differ(const std::vector<std::uint8_t>& a,const std::vector<std::uint8_t>& b) {
    size_t d=0; for(size_t i=0;i<a.size();++i) d+=a[i]!=b[i]; return d;
}
const char* algorithms[]={"direct","shared","sat64","sat32"};
const char* outputs[]={"flags_cpu","compact"};
}
int run_function(const std::string& out,int frames,std::uint64_t seed,int keep) {
    if(frames<2||keep<1) throw ConfigError("Functional run needs at least two frames");
    std::ofstream frame_file(out+"/frames.csv"),target_file(out+"/targets.csv"),region_file(out+"/regions.csv"),path_file(out+"/cuda-paths.csv");
    if(!frame_file||!target_file||!region_file||!path_file) throw WriteError("Cannot write functional tables");
    frame_file<<"condition,suite,frame,training,pfa,coefficient,valid_cuts,continuous_count,quantized_count,candidate_disagreement,clipping_count,clipping_fraction,quantized_fnv64\n";
    target_file<<"condition,frame,target,y,x,snr_db,in_valid_region,continuous,quantized\n";
    region_file<<"condition,frame,region,valid_cuts,continuous,quantized\n";
    path_file<<"condition,algorithm,output,frames,candidates,sum_mismatches,flag_mismatches,list_mismatches\n";
    size_t bad=0; auto list=conditions();
    for(size_t index=0;index<list.size();++index) {
        auto& c=list[index]; Config config{size,size,2,c.training,0}; config.coefficient=coefficient(c.pfa,config.training_cells()); config.validate();
        const int r=config.radius(); const std::uint64_t valid=std::uint64_t(size-2*r)*(size-2*r);
        std::vector<std::unique_ptr<Pipeline>> paths; struct Tally { size_t candidates=0,sums=0,flags=0,lists=0; }; std::vector<Tally> tally(8);
        for(int a=0;a<4;++a) for(int b=0;b<2;++b) paths.emplace_back(new Pipeline(config,PipelineOptions{Algorithm(a),Output(b),32,8,0,true}));
        for(int k=0;k<frames;++k) {
            Noise noise{seed,index,std::uint64_t(k)}; std::uint64_t clipped=0;
            auto power=power_frame(noise,size,size,c.targets,c.step?128:-1,10);
            auto q=quantize(power,clipped);
            auto oracle=reference_boxes(q,config); auto cont=continuous_flags(power,config,c.pfa);
            if(k<keep) { auto stem=out+"/inputs/"+c.name+"-"+std::to_string(k); save(stem+".u16",q); save(stem+".f64",power); }
            for(size_t p=0;p<paths.size();++p) {
                paths[p]->submit(q); while(!paths[p]->poll()) {}
                auto d=paths[p]->take(); auto& t=tally[p];
                t.candidates+=d.indices.size(); t.sums+=d.sums!=oracle.sums; t.flags+=d.flags!=oracle.flags; t.lists+=d.indices!=oracle.indices;
            }
            frame_file<<c.name<<','<<c.suite<<','<<k<<','<<c.training<<','<<c.pfa<<','<<config.coefficient<<','<<valid<<','
                <<std::count(cont.begin(),cont.end(),1)<<','<<oracle.indices.size()<<','<<differ(cont,oracle.flags)<<','<<clipped<<','<<double(clipped)/q.size()<<','<<fnv64(q.data(),q.size())<<'\n';
            for(size_t i=0;i<c.targets.size();++i) {
                auto& t=c.targets[i]; size_t at=size_t(t.y)*size+t.x; bool inside=t.y>=r&&t.y<size-r&&t.x>=r&&t.x<size-r;
                target_file<<c.name<<','<<k<<','<<i<<','<<t.y<<','<<t.x<<','<<t.snr_db<<','<<inside<<','<<int(cont[at])<<','<<int(oracle.flags[at])<<'\n';
            }
            if(c.step) {
                struct Region { const char* name; int low,high; };
                for(auto& region:{Region{"low_interior",r,128-r},Region{"edge_low",128-r,128},Region{"edge_high",128,128+r},Region{"high_interior",128+r,size-r}}) {
                    size_t a=0,b=0;
                    for(int y=0;y<size;++y) for(int x=region.low;x<region.high;++x) { a+=cont[size_t(y)*size+x]; b+=oracle.flags[size_t(y)*size+x]; }
                    region_file<<c.name<<','<<k<<','<<region.name<<','<<(size-2*r)*(region.high-region.low)<<','<<a<<','<<b<<'\n';
                }
            }
        }
        for(size_t p=0;p<paths.size();++p) {
            auto& t=tally[p];
            path_file<<c.name<<','<<algorithms[p/2]<<','<<outputs[p%2]<<','<<frames<<','<<t.candidates<<','<<t.sums<<','<<t.flags<<','<<t.lists<<'\n';
            bad+=t.sums+t.flags+t.lists;
        }
    }
    frame_file.close(); target_file.close(); region_file.close(); path_file.close();
    if(!frame_file||!target_file||!region_file||!path_file) throw WriteError("Functional table write failed");
    if(bad) throw CorrectnessError("Functional frames disagree across device paths");
    return 0;
}
}
