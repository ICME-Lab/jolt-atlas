#include <metal_stdlib>
using namespace metal;

// Canonical little-endian limbs modulo 2^128 - 0xa7f7.
using F = uint4;
constant uint delta = 0xa7f7;
inline F field_add(F a, F b) {
    uint carry = 0;
    for (uint i=0; i<4; ++i) {
        uint t=a[i]+carry, s=t+b[i];
        carry=(t<a[i]) | (s<t);
        a[i]=s;
    }
    if (carry || (all(a.yzw==uint3(~0u)) && a.x>=0u-delta)) {
        for (uint i=0, c=delta; i<4 && c; ++i) {
            uint t=a[i]+c; c=t<a[i]; a[i]=t;
        }
    }
    return a;
}
inline F field_sub(F a, F b) {
    uint borrow=0;
    for (uint i=0; i<4; ++i) {
        uint t=a[i]-borrow, s=t-b[i];
        borrow=(a[i]<borrow) | (t<b[i]); a[i]=s;
    }
    if (borrow) {
        for (uint i=0, c=delta; i<4 && c; ++i) {
            uint t=a[i]-c; c=a[i]<c; a[i]=t;
        }
    }
    return a;
}
inline F times(F a, F b) {
    uint limbs[8]={};
    for (uint i=0; i<4; ++i) {
        ulong carry=0;
        for (uint j=0; j<4; ++j) {
            ulong s=ulong(a[i])*b[j]+limbs[i+j]+carry;
            limbs[i+j]=uint(s); carry=s>>32;
        }
        limbs[i+4]=uint(carry);
    }
    F out; ulong carry=0;
    for (uint i=0; i<4; ++i) {
        ulong s=ulong(limbs[i+4])*delta+limbs[i]+carry;
        out[i]=uint(s); carry=s>>32;
    }
    ulong rest=carry*delta;
    return field_add(out,F(uint(rest),uint(rest>>32),0,0));
}
inline ulong rot(ulong x,uint n){return (x<<n)|(x>>(64-n));}
constant ulong rc[24]={1,0x8082,0x800000000000808a,0x8000000080008000,0x808b,0x80000001,
0x8000000080008081,0x8000000000008009,0x8a,0x88,0x80008009,0x8000000a,0x8000808b,
0x800000000000008b,0x8000000000008089,0x8000000000008003,0x8000000000008002,
0x8000000000000080,0x800a,0x800000008000000a,0x8000000080008081,0x8000000000008080,
0x80000001,0x8000000080008008};
inline void permutation(thread ulong *s) {
    for (uint r=0;r<24;r++) {
        ulong c[5];
        for(uint x=0;x<5;x++) c[x]=s[x]^s[x+5]^s[x+10]^s[x+15]^s[x+20];
        for(uint i=0;i<25;i++) s[i]^=c[(i+4)%5]^rot(c[(i+1)%5],1);
        ulong t=s[1]; uint x=1,y=0;
        for(uint i=1;i<=24;i++){
            uint z=(2*x+3*y)%5; x=y; y=z;
            ulong next=s[x+5*y]; s[x+5*y]=rot(t,(i*(i+1)/2)%64); t=next;
        }
        for(uint j=0;j<25;j+=5){
            for(uint k=0;k<5;k++) c[k]=s[j+k];
            for(uint k=0;k<5;k++) s[j+k]=c[k]^((~c[(k+1)%5])&c[(k+2)%5]);
        }
        s[0]^=rc[r];
    }
}
// Tail of a product Sumcheck. Two alternating halves keep folding in-place
// without overlapping another lane's input. The seed binds the public claim.
kernel void product_tail(device F *a, device F *b, device F *messages,
                         device ulong *chain, constant uint &count,
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup F zero[128], quadratic[128], point;
    for(uint n=count,r=0;n>1;n>>=1,r++){
        uint h=n/2;
        F g=0,q=0;
        for(uint i=lane;i<h;i+=128){
            g=field_add(g,times(a[i],b[i]));
            q=field_add(q,times(field_sub(a[i+h],a[i]),field_sub(b[i+h],b[i])));
        }
        zero[lane]=g; quadratic[lane]=q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint stride=64;stride;stride>>=1){
            if(lane<stride){
                zero[lane]=field_add(zero[lane],zero[lane+stride]);
                quadratic[lane]=field_add(quadratic[lane],quadratic[lane+stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(lane==0){
            messages[2*r]=zero[0]; messages[2*r+1]=quadratic[0];
            ulong state[25]={};
            for(uint i=0;i<4;i++) state[i]=chain[i];
            for(uint i=0;i<2;i++){
                state[4+i]=as_type<ulong2>(zero[0])[i];
                state[6+i]=as_type<ulong2>(quadratic[0])[i];
            }
            state[8]=6; state[16]=1ul<<63; // SHA3-256 over exactly 64 bytes
            permutation(state);
            for(uint i=0;i<4;i++) chain[i]=state[i];
            point=field_add(as_type<F>(ulong2(state[0],state[1])),F(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<h;i+=128){
            a[i]=field_add(a[i],times(point,field_sub(a[i+h],a[i])));
            b[i]=field_add(b[i],times(point,field_sub(b[i+h],b[i])));
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
}
