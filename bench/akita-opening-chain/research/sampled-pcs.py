"""Point the existing CUDA runner at the selected public matrix. Output a temporary translation unit."""

import sys
from pathlib import Path

p = Path(sys.argv[1]).read_text()
start = p.index("__global__ void fill_dense(")
end = p.index("struct Source", start)
p = (
    p[:start]
    + """#include "sampled.h"
static uint64_t* d_cycles;
static uint32_t* d_probes;
__global__ void fill_dense(uint64_t* data, size_t count, uint64_t seed, const uint64_t* a, const uint32_t* j){
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=size_t(gridDim.x)*blockDim.x)
        data[i]=sample::cell(a,j,i);
}

"""
    + p[end:]
)
p = p.replace("logical, seed);", "logical, seed, d_cycles, d_probes);")
p = p.replace(
    "    Peak peak;",
    """    std::ifstream chosen(dir+"/indices", std::ios::binary|std::ios::ate);
    size_t len=chosen.tellg();
    if(len!=256 && len!=512 && len!=1024) throw std::runtime_error("indices");
    chosen.seekg(0);
    std::ifstream encoded("cycles",std::ios::binary);
    std::vector<uint64_t> v(4*sample::C);
    std::vector<uint32_t> q(len/4);
    if(!encoded.read((char*)v.data(),8*v.size())||!chosen.read((char*)q.data(),len)) throw std::runtime_error("inputs");
    Buffer<uint64_t> a(v.size());
    Buffer<uint32_t> j(q.size());
    check(cudaMemcpy(d_cycles=a.pointer,v.data(),v.size()*8,cudaMemcpyHostToDevice),"cycles");
    check(cudaMemcpy(d_probes=j.pointer,q.data(),len,cudaMemcpyHostToDevice),"indices");
    Peak peak;""",
)
p = p.replace(
    "data[i]=sample::cell(a,j,i);",
    "data[i]=(!seed || (i>>22)%(seed>>32)==uint32_t(seed))?sample::cell(a,j,i):0;",
)
p = p.replace("logical, seed, d_cycles", "logical, 0, d_cycles")
p = p.replace(
    "            cudaGraphExecDestroy(commit);",
    r"""
            // Each run isolates one slot in each disjoint B slice, cutting down offline test work.
            if(std::getenv("CHECK_SLOTS")){
                auto& src=*sources[0];
                auto& cv=src.root.commitment;
                const size_t slots=q.size(), slices=slots==256?4:8, count=slots/slices;
                auto nw=cv.outer_coefficients;
                if(nw!=1024)throw std::runtime_error("unexpected uncompressed image");
                std::ofstream raw(dir+"/parts",std::ios::binary);
                auto write_raw=[&](){
                    std::vector<uint64_t> buf(nw);
                    check(cudaMemcpyAsync(buf.data(),cv.outer,8*nw,cudaMemcpyDeviceToHost,stream),"outer read");
                    check(cudaStreamSynchronize(stream),"outer sync");
                    raw.write((const char*)buf.data(),8*nw);
                };
                write_raw();
                for(int id=-1;id<(int)count;id++){
                    uint64_t mode=(count<<32)|uint32_t(id);
                    fill_dense<<<4096,256,0,stream>>>((uint64_t*)src.data.pointer,src.logical,mode,d_cycles,d_probes);
                    check(cudaGraphLaunch(commit,stream),"isolated slot");write_raw();
                }
                fill_dense<<<4096,256,0,stream>>>((uint64_t*)src.data.pointer,src.logical,0,d_cycles,d_probes);
                check(cudaGraphLaunch(commit,stream),"restore commitment");write_raw();
                if(!raw)throw std::runtime_error("write isolated slots");
            }
            cudaGraphExecDestroy(commit);""",
)
if "--planar" in sys.argv:
    p = p.replace("(i>>22)%", "(i>>21)%").replace(
        "slots=q.size(), slices=slots==256?4:8", "slots=2*q.size(), slices=8"
    )
print(p)
