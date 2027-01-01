#pragma once
#include "core.cuh"

namespace q3 {
G void range_hist(Shape h,const W* word,unsigned* hist){
    unsigned* dst=hist+65536*(blockIdx.x%256);
    for(int i=gid();i<1024*h.m;i+=stride()){
        unsigned k=word[i],votes=__match_any_sync(FULL,k);
        if(lane()+1==__ffs(votes))atomicAdd(dst+k,__popc(votes));
    }
}

// One owner for each stripe of 2^22 words or less. With two sweeps,
// only the owner of the key's top bit writes its partial count.
// With one sweep, each shared word counts a pair of adjacent keys.
template<int Passes> G void count_words(const W* word,int n,unsigned* hist){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,b=blockIdx.x/Passes,half=blockIdx.x%Passes;
    auto out=hist+65536*b;
    for(int i=t;i<32768;i+=1024)bins[i]=0;
    __syncthreads();
    for(int i=1024*b+t;i<n;i+=262144){
        unsigned k=word[i],votes=__match_any_sync(FULL,k);
        if(lane()+1!=__ffs(votes))continue;
        unsigned count=__popc(votes);
        if constexpr(Passes==2){
            if((k>>15)==unsigned(half))atomicAdd(bins+(k&32767),count);
        }else{
            // F3993-F3997. A low addition can signal both wraps.
            unsigned delta=count<<(16*(k&1));
            unsigned v=atomicAdd(bins+(k>>1),delta);
            if((v&65535)+(delta&65535)>=65536)atomicAdd(out+(k&~1u),1u);
            if(v+delta<v)atomicAdd(out+(k|1),1u);
        }
    }
    __syncthreads();
    for(int i=t;i<32768;i+=1024){
        unsigned v=bins[i];
        if constexpr(Passes==2)out[32768*half+i]=v;
        else{
            unsigned lo=out[2*i],hi=out[2*i+1];
            out[2*i]=(v&65535)+(lo<<16);
            out[2*i+1]=(v>>16)+(hi<<16)-lo;
        }
    }
}
constexpr int shared_bytes=32768*sizeof(unsigned);
inline int prepare_counts(){
    if(std::getenv("Q3_GLOBAL_HIST"))return 0;
    if(std::getenv("Q3_HALF_HIST")){
        GPU(cudaFuncSetAttribute(count_words<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
        return 2;
    }
    GPU(cudaFuncSetAttribute(count_words<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    return 1;
}
inline void count_range(Shape h,const W* word,unsigned* hist,cudaStream_t s,int method){
    if(method!=2)GPU(cudaMemsetAsync(hist,0,256*65536*4,s));
    if(method==1)count_words<1><<<256,1024,shared_bytes,s>>>(word,1024*h.m,hist);
    else if(method==2)count_words<2><<<512,1024,shared_bytes,s>>>(word,1024*h.m,hist);
    else range_hist<<<8192,256,0,s>>>(h,word,hist);
}
} // namespace q3
