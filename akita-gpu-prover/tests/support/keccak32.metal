// Bit-interleaved Keccak, retained only as a performance comparison.
struct DeviceState { uint2 lane[25]; uint absorb, squeeze, error, reserved; };
struct DeviceRound { uint round,degree,columns,terms,len,rounds,equality,bits; };
constant uint2 KECCAK_RC[24]={uint2(0x1u,0x0u),uint2(0x0u,0x89u),uint2(0x0u,0x8000008bu),uint2(0x0u,0x80008080u),uint2(0x1u,0x8bu),uint2(0x1u,0x8000u),uint2(0x1u,0x80008088u),uint2(0x1u,0x80000082u),uint2(0x0u,0xbu),uint2(0x0u,0xau),uint2(0x1u,0x8082u),uint2(0x0u,0x8003u),uint2(0x1u,0x808bu),uint2(0x1u,0x8000000bu),uint2(0x1u,0x8000008au),uint2(0x1u,0x80000081u),uint2(0x0u,0x80000081u),uint2(0x0u,0x80000008u),uint2(0x0u,0x83u),uint2(0x0u,0x80008003u),uint2(0x1u,0x80008088u),uint2(0x0u,0x80000088u),uint2(0x1u,0x8000u),uint2(0x0u,0x80008082u)};
constant uint KECCAK_ROT[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
inline uint unshuffle(uint x) {
    uint t=(x^(x>>1))&0x22222222u;x^=t^(t<<1);
    t=(x^(x>>2))&0x0c0c0c0cu;x^=t^(t<<2);
    t=(x^(x>>4))&0x00f000f0u;x^=t^(t<<4);
    t=(x^(x>>8))&0x0000ff00u;return x^t^(t<<8);
}
inline uint shuffle(uint x) {
    uint t=(x^(x>>8))&0x0000ff00u;x^=t^(t<<8);
    t=(x^(x>>4))&0x00f000f0u;x^=t^(t<<4);
    t=(x^(x>>2))&0x0c0c0c0cu;x^=t^(t<<2);
    t=(x^(x>>1))&0x22222222u;return x^t^(t<<1);
}
inline uint2 interleave(ulong word) {
    uint lo=unshuffle(uint(word)),hi=unshuffle(uint(word>>32));
    return uint2((lo&0xffffu)|(hi<<16),(lo>>16)|(hi&0xffff0000u));
}
inline ulong uninterleave(uint2 v) {return ulong(shuffle((v.x&0xffffu)|(v.y<<16)))|(ulong(shuffle((v.x>>16)|(v.y&0xffff0000u)))<<32);}
inline uint2 rol_lane(uint2 v,uint n) {
    return (n&1) ? uint2(rotate(v.y,(n+1)/2),rotate(v.x,n/2)) : rotate(v,uint2(n/2));
}
inline void device_permute(thread DeviceState& s) {
    for(uint round=0;round<24;++round) {
        uint2 c[5],d[5],b[25];
        #pragma unroll
        for(uint x=0;x<5;++x) c[x]=s.lane[x]^s.lane[x+5]^s.lane[x+10]^s.lane[x+15]^s.lane[x+20];
        #pragma unroll
        for(uint x=0;x<5;++x) d[x]=c[(x+4)%5]^rol_lane(c[(x+1)%5],1);
        #pragma unroll
        for(uint y=0;y<5;++y) {
            #pragma unroll
            for(uint x=0;x<5;++x) b[y+5*((2*x+3*y)%5)]=rol_lane(s.lane[x+5*y]^d[x],KECCAK_ROT[x+5*y]);
        }
        #pragma unroll
        for(uint y=0;y<5;++y) {
            #pragma unroll
            for(uint x=0;x<5;++x) s.lane[x+5*y]=b[x+5*y]^((~b[(x+1)%5+5*y])&b[(x+2)%5+5*y]);
        }
        s.lane[0]^=KECCAK_RC[round];
    }
}
inline void device_absorb_word(thread DeviceState& s,ulong word) {
    s.squeeze=17;if(s.absorb==17) {device_permute(s);s.absorb=0;}s.lane[s.absorb++]=interleave(word);
}
inline ulong device_squeeze_word(thread DeviceState& s) {
    s.absorb=0;if(s.squeeze==17) {device_permute(s);s.squeeze=0;}return uninterleave(s.lane[s.squeeze++]);
}
