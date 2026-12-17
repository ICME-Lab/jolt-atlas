#include "../cuda-readout/bulk.cu"
// Added to the same CUDA module. readout's final row projection has
// 32 partials per tile. Retain two halves before the last mixing bit.
GPU void halves(const E* v,const E* z,E* out) {
    u i=gid(),base=i/K*16*K+i%K;
    E a{};
#pragma unroll 4
    for(u j=0;j<16;++j) a=a+v[base+j*K]*z[j];
    out[i]=a;
}
// F3825–F3829. A warp reads consecutive words for any uniform offset.
// All 128 threads cooperate on the signed double window of one ring.
GPU void shortFold(const short* w,const u* offsets,u mass,u batch,int* out) {
    __shared__ int window[2048];
    u i=group()%512,a=group()/512*batch;
    int acc[8]{};
    for(u b=a;b<a+batch && b<2*M;++b) {
#pragma unroll
        for(u t=0;t<8;++t) {
            u k=tid()+T*t;
            int x=w[(b*512+i)*K+k],y=x+65408*((x+64)>>7);
            window[k]=y;window[k+K]=-y;
        }
        sync();
        for(u j=0;j<mass;++j) {
            u base=offsets[b*mass+j]+tid();
#pragma unroll
            for(u t=0;t<8;++t) acc[t]+=window[(base+T*t)&2047];
        }
        sync();
    }
#pragma unroll
    for(u t=0;t<8;++t) out[group()*K+tid()+T*t]=acc[t];
}
GPU void unpackFold(const int* v,u n,int* z) {
    u k=gid();int l=0,h=0;
    for(u b=0;b<n;b++){
        int x=v[b*512*K+k];int low=short(x);
        l+=low;h+=(x-low)/65536;
    }
    u i=2*(k/K)*K+k%K;
    z[i]=l;z[i+K]=h;
}
