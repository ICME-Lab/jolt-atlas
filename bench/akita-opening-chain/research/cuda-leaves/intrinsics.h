// Just the declarations used by the pinned sumcheck header and
// the SM90 intrinsics used by duplex.cuh in a headerless clang build.
#pragma once
#define __constant__ __attribute__((constant))
using cudaError_t=int;
using cudaEvent_t=void*;
using cudaStream_t=void*;
using size_t=__SIZE_TYPE__;
using uint8_t=unsigned char;
using uint32_t=unsigned;
struct X { u x; };
#define threadIdx X{tid()}
D u min(u x,u y) {return x<y?x:y;}
D U __shfl_sync(u,U x,int lane) {
    u a=at(u(x),u(lane)),b=at(u(x>>32),u(lane));
    return a|(U(b)<<32);
}
D u __reduce_xor_sync(u mask,u x) {
    u y;
    asm volatile("redux.sync.xor.b32 %0,%1,%2;":"=r"(y):"r"(x),"r"(mask));
    return y;
}
D u __ballot_sync(u mask,bool condition) {
    u y;
    asm volatile("{.reg .pred p; setp.ne.u32 p,%1,0; vote.sync.ballot.b32 %0,p,%2;}"
                 :"=r"(y):"r"(u(condition)),"r"(mask));
    return y;
}
D u __popc(u x) {return __builtin_popcount(x);}
