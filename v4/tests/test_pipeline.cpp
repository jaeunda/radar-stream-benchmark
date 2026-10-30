#include "rsb/pipeline.hpp"
#include "detection_cases.hpp"
#include <random>
#include <stdexcept>
#include <iostream>
void compare(const rsb::Detection& a,const rsb::Detection& b) {
    if(a.sums!=b.sums||a.flags!=b.flags||a.indices!=b.indices)
        throw std::runtime_error("Pipeline sum/flag/ordered-list mismatch");
}
int main() {
    try {
        rsb::cuda_validate_primitives();
        auto cases=rsb_test::detection_cases();
        std::mt19937 rng(20261030);
        for(auto dims : {std::pair<int,int>{65,97},{257,259},{1024,1024}})
            for(int t : {1,4,8,16}) {
                rsb_test::Case c{"random_or_max",{dims.first,dims.second,2,t,283684733},{},{}};
                c.power.resize(dims.first*dims.second);
                for(auto& x:c.power) x=dims.first==1024?65535:rng()%65536;
                cases.push_back(std::move(c));
            }
        for(const auto& c:cases) {
            auto expected=rsb::reference(c.power,c.config);
            for(auto algorithm:{rsb::Algorithm::direct,rsb::Algorithm::shared,rsb::Algorithm::sat64,rsb::Algorithm::sat32})
                for(auto output:{rsb::Output::flags_cpu,rsb::Output::compact})
                    for(auto shape:{std::pair<int,int>{16,16},{32,8},{8,32}})
                        for(int padding:{0,1}) {
                            rsb::PipelineOptions o{algorithm,output,shape.first,shape.second,padding,true};
                            compare(expected,rsb::cuda_detect(c.power,c.config,o));
                        }
        }
        // Arbitrary flags include borders and the final scan element; no CFAR mask.
        for(auto output:{rsb::Output::flags_cpu,rsb::Output::compact}) {
            rsb::PipelineOptions o; o.output=output;
            rsb::Pipeline pipeline({257,259,2,4,283684733},o);
            for(int kind:{0,1,2,0}) {
                std::vector<uint8_t> flags(257*259,0);
                std::vector<uint32_t> expected;
                for(uint32_t i=0;i<flags.size();++i) {
                    flags[i]=kind==1 || (kind==2 && (i%97==0 || i==flags.size()-1));
                    if(flags[i]) expected.push_back(i);
                }
                pipeline.prepare_flags(flags);
                pipeline.submit_return(); while(!pipeline.poll()) {}
                if(pipeline.take().indices!=expected) throw std::runtime_error("Artificial scan/scatter mismatch");
            }
        }
        // >=1000 frames per path and stream count, out-of-order Host consumption.
        rsb::Config c{65,97,2,4,283684733};
        std::vector<std::vector<uint16_t>> bank(4,std::vector<uint16_t>(65*97,0));
        bank[1][32*97+48]=65535;
        for(size_t i=0;i<bank[2].size();++i) {bank[2][i]=rng()%65536;bank[3][i]=(i+i/97)%2?65535:0;}
        std::vector<rsb::Detection> expected;for(auto& p:bank) expected.push_back(rsb::reference(p,c));
        for(auto algorithm:{rsb::Algorithm::direct,rsb::Algorithm::shared,rsb::Algorithm::sat64,rsb::Algorithm::sat32})
        for(auto output:{rsb::Output::flags_cpu,rsb::Output::compact})
        for(int streams:{1,2,4}) {
            rsb::PipelineOptions o{algorithm,output,32,8,1,true};
            std::vector<std::unique_ptr<rsb::Pipeline>> slots;
            for(int i=0;i<streams;++i) slots.emplace_back(new rsb::Pipeline(c,o));
            for(int frame=0;frame<1000;frame+=streams) {
                for(int slot=0;slot<streams;++slot) {
                    slots[slot]->submit(bank[(frame+slot)%bank.size()]);
                    bool refused=false;try {slots[slot]->submit(bank[0]);} catch(const std::logic_error&) {refused=true;}
                    if(!refused) throw std::runtime_error("Owned slot overwrite");
                }
                for(int slot=streams-1;slot>=0;--slot) {
                    while(!slots[slot]->poll()) {}
                    compare(expected[(frame+slot)%bank.size()],slots[slot]->take());
                }
            }
        }
        // Batches: frames keep independent lists, including a partial final batch.
        for(auto algorithm:{rsb::Algorithm::direct,rsb::Algorithm::shared,rsb::Algorithm::sat64,rsb::Algorithm::sat32})
        for(auto output:{rsb::Output::flags_cpu,rsb::Output::compact})
        for(int k:{1,2,4,8}) {
            rsb::PipelineOptions o{algorithm,output,32,8,0,false,k};
            rsb::Pipeline pipeline(c,o);
            for(int frame=0;frame<200;) {
                int used=1+(frame%k);
                std::vector<const std::vector<uint16_t>*> group;
                for(int i=0;i<used;++i) group.push_back(&bank[(frame+i)%bank.size()]);
                pipeline.submit_batch(group); while(!pipeline.poll()) {}
                auto results=pipeline.take_batch();
                if(int(results.size())!=used) throw std::runtime_error("Batch result count");
                for(int i=0;i<used;++i) if(results[i].indices!=expected[(frame+i)%bank.size()].indices) throw std::runtime_error("Batch list mismatch");
                frame+=used;
            }
        }
        std::cout<<"All pipeline algorithms, returns, padding, shapes and slot reuse passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
