// Isolate both weight walks. Only public shapes, Q4_K blocks and signed panels are synthetic.
#include "common/setting.h"
#include "weights_commitment/common.cuh"
#include "hash_commitment/hf_passes.cuh"
#include <cassert>

using Clock=std::chrono::steady_clock;
template<class T> T* device_array(size_t n){
    T* p; CK(cudaMalloc(&p,n*sizeof(T))); return p;
}
static unsigned long long random_word(unsigned long long i){
    i+=0x9e3779b97f4a7c15ULL;
    i=(i^(i>>30))*0xbf58476d1ce4e5b9ULL;
    i=(i^(i>>27))*0x94d049bb133111ebULL;
    return i^(i>>31);
}
int main(int argc,char** argv) {
    int trials=argc>1?atoi(argv[1]):2;
    rf::ShapeW s;
    s.L=48;s.d=5120;s.dh=128;s.hdR=64;s.dkv=1024;s.dq=5120;
    s.f=16384;s.fe=8192;s.NE=128;s.V=202048;
    auto w=rf::layoutW(s,18,128,0,1);
    assert(w.U.size()==386&&w.m0==3076096);
    constexpr int b=11,t=64,nb=22;
    constexpr size_t routed=128ULL*5120*8192/256*144, panel=512;
    auto st=cudaStreamPerThread;
    cudaStream_t load;
    CK(cudaStreamCreateWithFlags(&load,cudaStreamNonBlocking));
    blas::blas(st,nullptr,0);
    int8_t *cpu,*gpu[2];
    CK(cudaMallocHost(&cpu,routed));
    // Valid finite binary16 scale and minimum. Tile this tensor over routed experts.
    for(size_t i=0;i<routed/8;i++){
        auto a=random_word(i);
        if(i%18==0) a=(a&0xffffffff00000000ULL)|0x2c002c00;
        memcpy(cpu+8*i,&a,8);
    }
    cudaEvent_t used[2],ready[2];
    for(int i=0;i<2;i++){
        gpu[i]=device_array<int8_t>(routed);
        CK(cudaEventCreateWithFlags(&used[i],cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming));
        CK(cudaMemcpy(gpu[i],cpu,routed,cudaMemcpyHostToDevice));
    }
    Ext *eg=device_array<Ext>(2048+128);
    u64 *hv=device_array<u64>(nb*t);
    std::vector<u64> v((2048+128)*3);
    for(size_t i=0;i<v.size();i++)v[i]=random_word(i+3872)%hcp::P;
    CK(cudaMemcpy(eg,v.data(),8*v.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hv,v.data(),nb*t*8,cudaMemcpyHostToDevice));
    auto folded=device_array<Ext>(w.m0<<7);
    auto omega=device_array<Ext>(w.m0);
    auto columns=device_array<u64>(t*w.k);
    std::vector<u64> control[2];
    for(int trial=0;trial<=trials;trial++){
        for(int part=0;part<2;part++){
            rf::HfFold fold; rf::HfColumns cols;
            rf::HfPass* pass;
            if(part==0){
                fold.begin(w,b,eg,eg+2048,folded,omega);
                pass=&fold;
            } else{
                cols.begin(w,t,hv,nb,columns);
                pass=&cols;
            }
            CK(cudaDeviceSynchronize());
            auto t0=Clock::now();
            int n=0,blocks=0;
            size_t total=0;
            auto submit=[&](size_t bytes,auto call){
                int i=(n++)%2;total+=bytes;
                if(trial){
                    CK(cudaStreamWaitEvent(load,used[i],0));
                    CK(cudaMemcpyAsync(gpu[i],cpu,bytes,cudaMemcpyHostToDevice,load));
                    CK(cudaEventRecord(ready[i],load));
                    CK(cudaStreamWaitEvent(st,ready[i],0));
                }
                call(gpu[i]);CK(cudaEventRecord(used[i],st));
            };
            for(auto& x:w.U){
                if(x.X==7||x.X==8||x.X==10){
                    blocks++;
                    submit(routed,[&](int8_t* input){pass->blocks(x,input,0,nullptr,1.f,st);});
                } else{
                    for(size_t first=0;first<x.rows;first+=panel){
                        size_t rows=std::min(panel,x.rows-first),ld=(rows+15)/16*16;
                        submit(ld*w.k,[&](int8_t* input){pass->cells(input,ld,rows,x.off+first,st);});
                    }
                }
            }
            assert(blocks==72);
            pass->finish(st);CK(cudaDeviceSynchronize());
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
            std::vector<u64> check(4096);
            CK(cudaMemcpy(check.data(),part?columns:(u64*)omega,check.size()*8,cudaMemcpyDeviceToHost));
            if(!trial)control[part]=check;
            assert(control[part]==check&&std::count(check.begin(),check.end(),u64(0))<4096);
            printf("FlashProve part=%s streamed=%d trial=%d bytes=%zu routed_bytes=%zu ms=%.3f words_checked=4096\n",
                part?"HfColumns":"HfFold",int(trial!=0),trial,total,blocks*routed,ms);
            fflush(stdout);
            pass->wipe(st);CK(cudaDeviceSynchronize());pass->end();
        }
    }
    CK(cudaFreeHost(cpu));
    CK(cudaDeviceReset());
}
