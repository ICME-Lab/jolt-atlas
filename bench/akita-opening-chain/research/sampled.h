#pragma once
#include "fp64.cuh"
#include <cstdint>
namespace sample {
constexpr int C=1<<18, m=1532920, M=1<<21;
constexpr uint64_t gold=0xffffffff00000001ULL;
using akita_cuda::Ext;
#ifndef DIGIT_WIDTH
#define DIGIT_WIDTH 11
#endif
constexpr int width=DIGIT_WIDTH, digits=(64+width-1)/width, D=3*digits;
static_assert(width==11||width==13);
constexpr int bandBits=width==11?0:2, bands=width==11?1:3;
constexpr int bandRows=width==11?(1<<21):(1<<19);
constexpr uint64_t digitMask=(1u<<width)-1;
constexpr uint64_t bound=uint64_t(width==11?m:bandRows)*digitMask*0xffffffffu;
static_assert(bound<akita_cuda::modulus);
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
constexpr int pairs=71, ordinary=m-5120;
constexpr uint64_t offset=2155905152ULL;
AKITA_HD uint64_t encoded(const uint64_t *cycles,const uint32_t *probes,int s,int i){
    if(i>=m) return 0;
    const unsigned v=probes[s];
#ifdef SAMPLE_PACKED
    if(s<pairs){
        uint64_t result=0;
        for(unsigned h=0;h<2;h++){
            auto j=(2*s+h)*C/(2*pairs)+((v>>(16*h))&65535);
            auto a=cycles[(j+i)&(C-1)];
            auto word=uint32_t(offset+a-(a>2139062143?gold:0));
            result|=uint64_t(word)<<(32*h);
        }
        return result;
    }
#endif
    return cycles[(v&~unsigned(C-1))|((v+i)&(C-1))];
}
AKITA_HD uint64_t cell(const uint64_t *cycles,const uint32_t *probes,uint64_t idx){
#ifdef SAMPLE_PLANAR
    auto v=encoded(cycles,probes,idx>>22,idx&(M-1));
    return uint32_t(v>>(32*((idx>>21)&1)));
#else
    auto v=encoded(cycles,probes,idx>>22,(idx>>1)&(M-1));
    return uint32_t(v>>(32*(idx&1)));
#endif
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
