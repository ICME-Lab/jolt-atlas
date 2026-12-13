#pragma once
#include "fp64.cuh"
#include <cstdint>
namespace sample {
constexpr int C=1<<18, m=1532920, M=1<<21;
constexpr uint64_t gold=0xffffffff00000001ULL;
using akita_cuda::Ext;
AKITA_HD uint64_t rnd(uint64_t x){
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
AKITA_HD uint64_t coefficient(int request,int h,int i){
    auto v=rnd(((request*3ULL+h+1)<<24)+i);
    return v>=gold?v-gold:v;
}
AKITA_HD uint64_t encoded(const uint64_t *cycles,const uint32_t *probes,int s,int i){
    if(i>=m) return 0;
    const unsigned v=probes[s];
    return cycles[(v&~unsigned(C-1))|((v+i)&(C-1))];
}
AKITA_HD uint64_t cell(const uint64_t *cycles,const uint32_t *probes,uint64_t idx){
    auto v=encoded(cycles,probes,idx>>22,(idx>>1)&(M-1));
    return uint32_t(v>>(32*(idx&1)));
}
AKITA_HD Ext scale(Ext a,uint64_t b){
    return {akita_cuda::reduce(akita_cuda::wide(a.c0,b)),akita_cuda::reduce(akita_cuda::wide(a.c1,b))};
}
AKITA_HD Ext eq_weight(unsigned j,const Ext *p,int n){
    Ext w{1,0};
    for(int i=0;i<n;++i)w=w*(((j>>i)&1)?p[i]:Ext{1,0}-p[i]);
    return w;
}
}
