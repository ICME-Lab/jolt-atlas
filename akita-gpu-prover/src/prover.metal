#include <metal_stdlib>
using namespace metal;

// Canonical little-endian limbs modulo 2^128 - 0xffffa7f7.
using F = uint4;
constant uint delta = 0xffffa7f7;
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
struct Pair { F zero, quadratic; };
inline Pair combine(Pair a, Pair b) {
    return {field_add(a.zero,b.zero),field_add(a.quadratic,b.quadratic)};
}
inline Pair product(F a, F b, F upper_a, F upper_b) {
    return {times(a,b),times(field_sub(upper_a,a),field_sub(upper_b,b))};
}
inline void reduce(threadgroup Pair *scratch, Pair v, uint lane) {
    scratch[lane]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=64;stride;stride>>=1){
        if(lane<stride) scratch[lane]=combine(scratch[lane],scratch[lane+stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
inline F absorb(device ulong *chain, device Pair *message, Pair value) {
    *message=value;
    ulong s[25]={};
    for(uint i=0;i<4;i++) s[i]=chain[i];
    for(uint i=0;i<2;i++){
        s[4+i]=as_type<ulong2>(value.zero)[i];
        s[6+i]=as_type<ulong2>(value.quadratic)[i];
    }
    s[8]=6; s[16]=1ul<<63;
    permutation(s);
    for(uint i=0;i<4;i++) chain[i]=s[i];
    return field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
}
inline F fold(F lower,F upper,F point) {
    return field_add(lower,times(point,field_sub(upper,lower)));
}
kernel void product_parts(device const F *a,device const F *b,device Pair *parts,
                          constant uint &half_count,uint gid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[128];
    Pair v={};
    uint begin=gid*512;
    for(uint i=begin+lane;i<min(begin+512,half_count);i+=128)
        v=combine(v,product(a[i],b[i],a[i+half_count],b[i+half_count]));
    reduce(scratch,v,lane);
    if(!lane) parts[gid]=scratch[0];
}
kernel void product_round(device const Pair *parts,device Pair *message,device ulong *chain,
                          constant uint &count,uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[128];
    Pair v={};
    for(uint i=lane;i<count;i+=128) v=combine(v,parts[i]);
    reduce(scratch,v,lane);
    if(!lane) absorb(chain,message,scratch[0]);
}
kernel void product_fold(device F *a,device F *b,device const ulong2 *chain,
                         constant uint &half_count,uint i [[thread_position_in_grid]]) {
    if(i>=half_count) return;
    F t=field_add(as_type<F>(chain[0]),F(0));
    a[i]=fold(a[i],a[i+half_count],t);
    b[i]=fold(b[i],b[i+half_count],t);
}
kernel void product_tail(device F *a, device F *b, device Pair *messages,
                         device ulong *chain, constant uint &count,
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[128];
    threadgroup F point;
    for(uint n=count,r=0;n>1;n>>=1,r++){
        uint h=n/2;
        Pair v={};
        for(uint i=lane;i<h;i+=128) v=combine(v,product(a[i],b[i],a[i+h],b[i+h]));
        reduce(scratch,v,lane);
        if(!lane) point=absorb(chain,messages+r,scratch[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<h;i+=128){
            a[i]=fold(a[i],a[i+h],point);
            b[i]=fold(b[i],b[i+h],point);
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
}

// Coordinates and row bits are both ordered most significant first.
kernel void row_weights(device const F *point,device F *eq,constant uint &rows,
                        uint i [[thread_position_in_grid]]) {
    if(i>=rows) return;
    F weight=F(1,0,0,0);
    for(uint mask=rows>>1,j=0;mask;mask>>=1,j++)
        weight=times(weight,(i&mask)?point[j]:field_sub(F(1,0,0,0),point[j]));
    eq[i]=weight;
}
inline F scale_word(F a,uint b) {
    ulong carry=0;
    for(uint i=0;i<4;i++){
        ulong v=ulong(a[i])*b+carry;
        a[i]=uint(v); carry=v>>32;
    }
    ulong k=carry*delta;
    return field_add(a,F(uint(k),uint(k>>32),0,0));
}
template<typename T>
inline void contract(device const T *matrix,device const F *eq, device F *out,
                     uint2 shape,uint i) {
    uint col=i%shape.y, start=(i/shape.y)*32;
    if(start>=shape.x) return;
    F sum=0;
    for(uint row=start;row<min(start+32,shape.x);row++){
        int value=matrix[size_t(row)*shape.y+col];
        F term=scale_word(eq[row],uint(abs(value)));
        sum=value<0?field_sub(sum,term):field_add(sum,term);
    }
    out[i]=sum;
}
#define CONTRACT(name,T) kernel void name(device const T *matrix,device const F *eq,device F *out,constant uint2 &shape,uint i [[thread_position_in_grid]]){contract(matrix,eq,out,shape,i);}
CONTRACT(project_inputs,int)
CONTRACT(project_weights,short)

kernel void project_sum(device const F *partial,device F *out,constant uint2 &shape,
                        uint i [[thread_position_in_grid]]) {
    if(i>=shape.y) return;
    F sum=0;
    for(uint tile=0;tile<shape.x;tile++) sum=field_add(sum,partial[size_t(tile)*shape.y+i]);
    out[i]=sum;
}
