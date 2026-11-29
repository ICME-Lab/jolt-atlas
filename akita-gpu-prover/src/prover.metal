#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using F = jolt::Fp128<0xffffa7f7u>;
constant uint TG = 128;
struct Meta { uint kind, len, base_round, reserved; };
struct Params { uint len, round, columns, terms, degree; uint extra[3]; };
struct Term { F coefficient; uint factors[5]; uint degree; uint reserved[2]; };
struct Scales { F a, b; };

inline F field_at(device const uint* data, uint i) {
    return F{uint4(data[4*i], data[4*i+1], data[4*i+2], data[4*i+3])};
}
inline void put_field(device uint* data, uint i, F v) {
    for (uint j=0; j<4; ++j) data[4*i+j] = v.limb[j];
}
inline int digit_at(device const uint* data, uint i) {
    return int(char((data[i/4] >> (8*(i%4))) & 255));
}
inline F field_power2(uint bit) {uint4 v=uint4(0);v[bit/32]=1u<<(bit%32);return F{v};}
inline F original(device const uint* data, Meta m, uint i) {
    if (i >= m.len) return F::zero();
    if (m.kind == 0) return field_at(data, i+m.reserved);
    uint kind=m.kind&255u;
    if(kind>=10 && kind<=14) {
        long x=int(data[i]),lower=int(m.reserved),last=m.kind>>8;
        long v=kind==10 ? long(x>=0) : kind==11 ? (x<0 ? -x : x) : kind==12 ? clamp(x-lower,0l,last) : kind==13 ? max(lower-x,0l) : max(x-lower-last,0l);
        return F::from_i64(v);
    }
    if (m.kind == 9) { uint stride=1u<<data[2]; return F::from_u64(uint(i/stride<data[0] && i%stride<data[1])); }
    if (m.kind == 8) return mul_u64(field_power2(4*((i/16)%m.reserved)),ulong(i%16));
    if (m.kind == 15) {uint bits=m.reserved&255,chunks=m.reserved>>8;return F::from_u64(uint((i/16)%chunks==(bits-1)/4 && i%16>=(1u<<(bits%4))));}
    if (m.kind == 5) return F::from_i64(int(data[i]));
    if (m.kind == 6) return F::from_u64(data[i]);
    if (m.kind == 1) return F::from_i64(digit_at(data, i));
    if (m.kind == 2) {
        uint row = i/16;
        uint a = (data[row/4] >> (8*(row%4))) & 255;
        return F::from_u64(uint(a == i%16));
    }
    if (m.kind == 4) { long d=digit_at(data,i); return F::from_i64(d*(d+1)); }
    F v = F::one();
    for (uint j=0; (1u<<j)<m.len; ++j) {
        F r = field_at(data, j);
        v = v * ((i & (1u<<j)) ? r : F::one()-r);
    }
    return v;
}
inline F sample(device const uint* data, Meta m, uint index, device const F* challenges, uint round) {
    if(m.kind==9) {
        F mask=F::one();uint start=0;
        for(uint axis=0;axis<2;++axis) {
            uint bits=data[2+axis],limit=data[1-axis];F sum=F::zero(),prefix=F::one();
            if(limit==(1u<<bits)) sum=F::one();
            else for(int k=int(bits)-1;k>=0;--k) {
                uint j=start+uint(k);F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);
                if(limit&(1u<<uint(k))) {sum=sum+prefix*(F::one()-x);prefix=prefix*x;}
                else prefix=prefix*(F::one()-x);
            }
            mask=mask*sum;start+=bits;
        }
        return mask;
    }
    if(m.kind==15) {
        uint bits=m.reserved&255,chunks=m.reserved>>8;F valid=F::one(),digit=F::one();
        for(uint j=bits%4;j<4;++j) {F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);valid=valid*(F::one()-x);}
        for(uint k=0;(1u<<k)<chunks;++k) {uint j=4+k;F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);digit=digit*((((bits-1)/4)&(1u<<k)) ? x : F::one()-x);}
        return (F::one()-valid)*digit;
    }
    if(m.kind==8) {
        F address=F::zero(),place=F::one();
        for(uint j=0;j<4;++j) {
            F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);
            address=address+F::from_u64(1u<<j)*x;
        }
        for(uint k=0;(1u<<k)<m.reserved;++k) {
            uint j=4+k;
            F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);
            place=place*(F::one()+(field_power2(4*(1u<<k))-F::one())*x);
        }
        return address*place;
    }
    if (m.kind == 3) {
        F v = F::one();
        for (uint j=0; (1u<<j)<m.len; ++j) {
            F p = field_at(data,j);
            F x = j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);
            v = v * ((F::one()-p)*(F::one()-x) + p*x);
        }
        return v;
    }
    uint extra = round-m.base_round;
    F value = F::zero();
    for (uint low=0; low<(1u<<extra); ++low) {
        F w=F::one();
        for (uint j=0; j<extra; ++j) w=w*((low&(1u<<j)) ? challenges[m.base_round+j] : F::one()-challenges[m.base_round+j]);
        value=value+w*original(data,m,(index<<extra)|low);
    }
    return value;
}
#define INPUTS device const uint* c0 [[buffer(0)]], device const uint* c1 [[buffer(1)]], device const uint* c2 [[buffer(2)]], device const uint* c3 [[buffer(3)]], device const uint* c4 [[buffer(4)]], device const uint* c5 [[buffer(5)]], device const uint* c6 [[buffer(6)]], device const uint* c7 [[buffer(7)]], device const uint* c8 [[buffer(8)]], device const uint* c9 [[buffer(9)]], device const uint* c10 [[buffer(10)]], device const uint* c11 [[buffer(11)]]
#define POINTERS device const uint* columns[12] = {c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11}
// FlashProve token_sumcheck.cuh: tsc_pairs combines pending folding and
// the next sums. Each thread writes its own pair into a distinct allocation.
kernel void round_sum(INPUTS, device const Meta* meta [[buffer(12)]], device const Term* terms [[buffer(13)]], device const F* challenges [[buffer(14)]], device F* out [[buffer(15)]], constant Params& p [[buffer(16)]], device uint* folded [[buffer(17)]], uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    POINTERS;
    F total[6]; for (uint j=0;j<6;++j) total[j]=F::zero();
    if (i<p.len) {
        F lo[12], delta[12]; F weight=F::one();
        for(uint c=0;c<p.columns;++c) {
            if(p.extra[0]==c+1) {
                // Remaining Boolean equality only; no prefix factor or division.
                for(uint j=p.round+1;(1u<<j)<meta[c].len;++j) {
                    F tau=field_at(columns[c],j);
                    weight=weight*((i&(1u<<(j-p.round-1))) ? tau : F::one()-tau);
                }
                lo[c]=F::one();delta[c]=F::zero();continue;
            }
            lo[c]=sample(columns[c],meta[c],2*i,challenges,p.round);
            F hi=sample(columns[c],meta[c],2*i+1,challenges,p.round);
            delta[c]=hi-lo[c];
            if(p.extra[1]&(1u<<c)) {
                uint offset=popcount(p.extra[1]&((1u<<c)-1))*2*p.len;
                put_field(folded,offset+2*i,lo[c]);put_field(folded,offset+2*i+1,hi);
            }
        }
        for(uint k=0;k<p.terms;++k) {
            F q[6]; for(uint j=0;j<6;++j) q[j]=F::zero(); q[0]=terms[k].coefficient;
            for(uint f=0;f<terms[k].degree;++f) {
                uint c=terms[k].factors[f];
                for(int j=int(f)+1;j>=0;--j) q[j]=q[j]*lo[c]+(j>0 ? q[j-1]*delta[c] : F::zero());
            }
            for(uint j=0;j<=p.degree;++j) total[j]=total[j]+weight*q[j];
        }
    }
    threadgroup F scratch[128*6];
    for(uint j=0;j<=p.degree;++j) scratch[j*TG+t]=total[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=TG/2;step;step/=2) {
        if(t<step) for(uint j=0;j<=p.degree;++j) scratch[j*TG+t]=scratch[j*TG+t]+scratch[j*TG+t+step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) for(uint j=0;j<=p.degree;++j) out[group*(p.degree+1)+j]=scratch[j*TG];
}
kernel void reduce(device const F* in [[buffer(0)]], device F* out [[buffer(1)]], constant uint2& p [[buffer(2)]], uint t [[thread_index_in_threadgroup]], uint c [[threadgroup_position_in_grid]]) {
    F value=F::zero(); for(uint i=t;i<p.x;i+=TG) value=value+in[i*p.y+c];
    threadgroup F scratch[128]; scratch[t]=value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {
        if(t<s) scratch[t]=scratch[t]+scratch[t+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) out[c]=scratch[0];
}
kernel void bind_columns(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant Meta& m [[buffer(2)]], device const F* point [[buffer(3)]], constant uint2& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if(i<p.x) put_field(out,i,sample(in,m,i,point,p.y));
}
kernel void end_values(INPUTS, device const Meta* meta [[buffer(12)]], device const F* point [[buffer(13)]], device F* out [[buffer(14)]], constant uint2& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    POINTERS; if(i<p.x) out[i]=sample(columns[i],meta[i],0,point,p.y);
}
kernel void gram(INPUTS, device const Meta* meta [[buffer(12)]], device const Term* terms [[buffer(13)]], device const F* point [[buffer(14)]], device F* out [[buffer(15)]], constant Params& p [[buffer(16)]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    POINTERS;
    uint width=1u<<p.degree, entry=group% (width*width), tile=group/(width*width);
    uint high=tile*TG+t;
    F sum=F::zero();
    if(high<p.len) for(uint k=0;k<p.terms;++k) {
        uint a=terms[k].factors[0], b=terms[k].factors[1];
        sum=sum+terms[k].coefficient * sample(columns[a],meta[a],high*width+entry/width,point,p.round)
            * sample(columns[b],meta[b],high*width+entry%width,point,p.round);
    }
    threadgroup F scratch[128]; scratch[t]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {
        if(t<s) scratch[t]=scratch[t]+scratch[t+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) out[tile*width*width+entry]=scratch[0];
}

inline uint4 centered(F value) {
    uint4 h=uint4(0x80002c04u,0xffffffffu,0xffffffffu,0x7fffffffu);
    bool negative=false;
    for(int j=3;j>=0;--j) { if(value.limb[j]!=h[j]) {negative=value.limb[j]>h[j];break;} }
    if(!negative) return value.limb;
    uint4 result=value.limb;
    ulong carry=0xffffa7f7ul;
    for(uint j=0;j<4;++j) { carry+=result[j]; result[j]=uint(carry); carry>>=32; }
    return result;
}
inline int take_digit(thread uint4& value, uint bits) {
    uint base=1u<<bits;
    int digit=int(value.x&(base-1));
    bool carry=digit>=int(base/2);
    digit-=carry ? int(base) : 0;
    value=uint4((value.x>>bits)|(value.y<<(32-bits)),(value.y>>bits)|(value.z<<(32-bits)),(value.z>>bits)|(value.w<<(32-bits)),uint(int(value.w)>>bits));
    ulong c=uint(carry);
    for(uint j=0;j<4;++j) { c+=value[j]; value[j]=uint(c); c>>=32; }
    return digit;
}
kernel void decompose(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], device atomic_uint* failure [[buffer(2)]], constant uint4& p [[buffer(3)]], uint word [[thread_position_in_grid]]) {
    if(word>=(p.w+3)/4) return;
    uint packed=0;
    for(uint b=0;b<4;++b) {
        uint index=4*word+b;
        if(index>=p.w) break;
        uint cell=index/p.z, position=index%p.z;
        uint4 value=centered(field_at(in,cell));
        int digit=0;
        for(uint j=0;j<=position;++j) digit=take_digit(value,p.y);
        packed|=(uint(digit)&255u)<<(8*b);
        if(position+1==p.z && any(value!=uint4(0))) atomic_store_explicit(failure,1u,memory_order_relaxed);
    }
    out[word]=packed;
}
kernel void recompose(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant uint4& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i>=p.x) return;
    F value=F::zero(), base=F::from_u64(1ul<<p.y);
    for(uint j=p.z;j>0;--j) value=value*base+F::from_i64(digit_at(in,i*p.z+j-1));
    put_field(out,i,value);
}
kernel void digit_norm(device const uint* in [[buffer(0)]], device F* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    uint i=group*TG+t;
    long digit=i<n ? digit_at(in,i) : 0;
    threadgroup F scratch[128]; scratch[t]=F::from_u64(ulong(digit*digit));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {
        if(t<s) scratch[t]=scratch[t]+scratch[t+s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) out[group]=scratch[0];
}

kernel void ntt(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], device const uint* params [[buffer(2)]], device const uint* roots [[buffer(3)]], constant uint4& p [[buffer(4)]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    uint n=p.x, prime=group/p.y, poly=group%p.y, q=params[4*prime];
    uint root_offset=prime*4*n;
    threadgroup uint data[1024];
    for(uint k=0;k<2;++k) {
        uint i=2*t+k;
        uint rev=reverse_bits(i)>>(32-ctz(n));
        uint index=poly*n+rev;
        uint value=0;
        if(p.z==0) {
            F f=field_at(in,index);
            for(int j=3;j>=0;--j) value=uint((ulong(value)*params[4*prime+1]+f.limb[j])%q);
        } else if(p.z==1) {
            int digit=digit_at(in,index);
            value=digit<0 ? q-uint(-digit) : uint(digit);
        } else if(p.z==3) {
            uint row=index/16;
            value=uint(((in[row/4]>>(8*(row%4)))&255)==index%16);
        } else value=in[prime*p.y*n+index];
        data[i]=p.w ? value : uint(ulong(value)*roots[root_offset+rev]%q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint omega_offset=root_offset+(p.w ? 3*n : 2*n);
    for(uint span=1;span<n;span*=2) {
        uint j=t%span, a=(t/span)*(2*span)+j;
        uint u=data[a], v=uint(ulong(data[a+span])*roots[omega_offset+j*n/(2*span)]%q);
        uint sum=u+v;
        data[a]=sum>=q ? sum-q : sum;
        data[a+span]=u>=v ? u-v : u+q-v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint k=0;k<2;++k) {
        uint i=2*t+k;
        uint value=data[i];
        if(p.w) value=uint(ulong(value)*params[4*prime+2]%q), value=uint(ulong(value)*roots[root_offset+n+i]%q);
        out[(prime*p.y+poly)*n+i]=value;
    }
}
kernel void ntt_dot(device const uint* key [[buffer(0)]], device const uint* witness [[buffer(1)]], device uint* out [[buffer(2)]], device const uint* params [[buffer(3)]], constant uint4& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if(i>=6*p.x*p.y*p.w) return;
    uint prime=i/(p.x*p.y*p.w), batch=(i/(p.x*p.y))%p.w, row=(i/p.x)%p.y, coefficient=i%p.x, q=params[4*prime];
    ulong sum=0;
    for(uint c=0;c<p.z;++c) {
        sum+=ulong(key[((prime*p.y+row)*p.z+c)*p.x+coefficient])*witness[((prime*p.w+batch)*p.z+c)*p.x+coefficient];
        if((c&7)==7) sum%=q;
    }
    out[i]=uint(sum%q);
}
kernel void crt(device const uint* residues [[buffer(0)]], device uint* out [[buffer(1)]], device const uint* params [[buffer(2)]], device const uint* inverse [[buffer(3)]], device const F* products [[buffer(4)]], constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if(i>=n) return;
    uint digits[6]; F value=F::zero();
    for(uint k=0;k<6;++k) {
        uint q=params[4*k], x=residues[k*n+i];
        for(uint j=0;j<k;++j) {
            uint d=digits[j]%q;
            x=uint(ulong(x>=d ? x-d : x+q-d)*inverse[k*6+j]%q);
        }
        digits[k]=x; value=value+mul_u64(products[k],x);
    }
    bool negative=false;
    for(int k=5;k>=0;--k) {
        uint span=(params[4*k]-1)/2;
        if(digits[k]!=span) { negative=digits[k]>span; break; }
    }
    if(negative) value=value-products[6];
    put_field(out,i,value);
}
kernel void linear_map(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]], device uint* out [[buffer(2)]], constant Meta& ma [[buffer(3)]], constant Meta& mb [[buffer(4)]], constant Scales& scale [[buffer(5)]], constant uint2& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if(i<p.x) put_field(out,i,original(a,ma,i)*scale.a+original(b,mb,i)*scale.b);
}
kernel void public_values(device const uint* in [[buffer(0)]], device F* out [[buffer(1)]], constant Meta& meta [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if(i<n) out[i]=original(in,meta,i);
}
inline ulong2 norm_add(ulong2 a, ulong2 b, device atomic_uint* failure) {
    ulong lo=a.x+b.x, hi=a.y+b.y;
    bool overflow=hi<a.y;
    ulong carry=ulong(lo<a.x), final_hi=hi+carry;
    if(overflow || final_hi<hi) atomic_store_explicit(failure,1u,memory_order_relaxed);
    return ulong2(lo,final_hi);
}
kernel void response_norm(device const uint* in [[buffer(0)]], device ulong2* out [[buffer(1)]], device atomic_uint* failure [[buffer(2)]], constant uint& n [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    uint i=group*TG+t;
    ulong2 squared=ulong2(0);
    if(i<n) {
        uint4 v=centered(field_at(in,i));
        if(int(v.w)<0) {
            v=~v; ulong carry=1;
            for(uint j=0;j<4;++j) {carry+=v[j];v[j]=uint(carry);carry>>=32;}
        }
        if(v.z!=0 || v.w!=0) atomic_store_explicit(failure,1u,memory_order_relaxed);
        else {
            ulong x=ulong(v.x)|(ulong(v.y)<<32);
            squared=ulong2(x*x,mulhi(x,x));
        }
    }
    threadgroup ulong2 scratch[128];scratch[t]=squared;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {
        if(t<s) scratch[t]=norm_add(scratch[t],scratch[t+s],failure);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) out[group]=scratch[0];
}
kernel void response_norm_reduce(device const ulong2* in [[buffer(0)]], device ulong2* out [[buffer(1)]], device atomic_uint* failure [[buffer(2)]], constant uint& n [[buffer(3)]], uint t [[thread_index_in_threadgroup]]) {
    ulong2 sum=ulong2(0);
    for(uint i=t;i<n;i+=TG) sum=norm_add(sum,in[i],failure);
    threadgroup ulong2 scratch[128];scratch[t]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {
        if(t<s) scratch[t]=norm_add(scratch[t],scratch[t+s],failure);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t==0) out[0]=scratch[0];
}
kernel void copy_digits(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant uint4& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint count=((p.y%4)+p.z+3)/4;
    if(i>=count) return;
    uint word=p.w+i, value=out[word];
    for(uint byte=0;byte<4;++byte) {
        uint position=4*word+byte;
        if(position>=p.y && position-p.y<p.z) {
            uint source=p.x+position-p.y;
            uint bits=(in[source/4]>>(8*(source%4)))&255u;
            value=(value&~(255u<<(8*byte)))|(bits<<(8*byte));
        }
    }
    out[word]=value;
}

// FlashProve products.cuh reuses prepared coefficient vectors. Split equality
// factors are shared by every feature, with the high factor applied once per
// partial sum. Integer inputs use Jolt's narrow multiply, not a general F*F.
kernel void contract_axis(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],device const F* weights [[buffer(2)]],constant Meta& meta [[buffer(3)]],constant uint4& p [[buffer(4)]],uint job [[thread_position_in_grid]]) {
    uint blocks=p.y/p.w;if(job>=blocks*p.z) return;
    uint block=job/p.z,i=job%p.z,outer=i/p.x,inner=i%p.x;F sum=F::zero();
    for(uint k=0;k<p.w;++k) {
        uint j=block*p.w+k,at=(outer*p.y+j)*p.x+inner;
        F w=weights[k];
        if(meta.kind==5) sum=sum+mul_i64(w,long(int(in[at])));
        else if(meta.kind==6) sum=sum+mul_u64(w,ulong(in[at]));
        else sum=sum+w*original(in,meta,at);
    }
    put_field(out,job,sum*weights[p.w+block]);
}
kernel void contract_reduce(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],constant uint2& p [[buffer(2)]],uint t [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    F sum=F::zero();for(uint j=t;j<p.y;j+=TG) sum=sum+field_at(in,j*p.x+group);
    threadgroup F scratch[128];scratch[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {if(t<s) scratch[t]=scratch[t]+scratch[t+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(t==0) put_field(out,group,scratch[0]);
}
// Four adjacent coefficients share one packed word. Each is decomposed once,
// not once again for every digit; the layout is [ring][digit][coefficient].
kernel void digit_planes(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],device atomic_uint* failure [[buffer(2)]],constant uint4& p [[buffer(3)]],uint word [[thread_position_in_grid]]) {
    if(4*word>=p.x) return;
    uint4 v[4];for(uint b=0;b<4;++b) v[b]=centered(field_at(in,4*word+b));
    uint ring=4*word/p.w, coefficient=4*word%p.w;
    for(uint digit=0;digit<p.z;++digit) {
        uint packed=0;
        for(uint b=0;b<4;++b) packed|=(uint(take_digit(v[b],p.y))&255u)<<(8*b);
        out[(ring*p.z+digit)*(p.w/4)+coefficient/4]=packed;
    }
    for(uint b=0;b<4;++b) if(any(v[b]!=uint4(0))) atomic_store_explicit(failure,1u,memory_order_relaxed);
}
inline uint4 add_signed64(uint4 a,long value) {
    ulong carry=0;ulong u=ulong(value);uint sign=value<0 ? 0xffffffffu : 0;
    uint4 b=uint4(uint(u),uint(u>>32),sign,sign);
    for(uint j=0;j<4;++j) {carry+=ulong(a[j])+b[j];a[j]=uint(carry);carry>>=32;}
    return a;
}
// FlashProve products.cuh: split integers into small exact products, then
// reconstruct. Metal uses mixed half-input/float-accumulator matrix operations.
// Each balanced byte lies in [-128,128]; 128*128^2 <= 2^21, so every partial
// product and sum is an exactly represented float32 integer. Partial sums are
// converted to integers BEFORE accumulation across 128-wide slabs.
inline uint4 add_shifted(uint4 total,int value,uint shift) {
    uint magnitude=value<0 ? uint(-long(value)) : uint(value);
    uint4 part=uint4(0);uint word=shift/32,bits=shift%32;
    part[word]=magnitude<<bits;
    if(bits!=0) part[word+1]=magnitude>>(32-bits);
    if(value<0) {part=~part;ulong c=1;for(uint j=0;j<4;++j) {c+=part[j];part[j]=uint(c);c>>=32;}}
    ulong carry=0;for(uint j=0;j<4;++j) {carry+=ulong(total[j])+part[j];total[j]=uint(carry);carry>>=32;}
    return total;
}
inline void finish_projection(uint4 sum,int bias,uint bits,device uint* out,device uint* rem,device atomic_uint* failure,uint i) {
    sum=add_signed64(sum,long(bias)*long(1ul<<bits));
    uint low=bits==0 ? sum.x : (sum.x>>bits)|(sum.y<<(32-bits));
    uint sign=int(low)<0 ? 0xffffffffu : 0;
    bool ok=sum.z==sign && sum.w==sign && (bits==0 ? sum.y==sign : uint(int(sum.y)>>bits)==sign);
    if(!ok) atomic_store_explicit(failure,1u,memory_order_relaxed);
    out[i]=low;rem[i]=bits==0 ? 0 : sum.x&((1u<<bits)-1);
}
kernel void project_matrix(device const uint* x [[buffer(0)]],device const uint* w [[buffer(1)]],device const uint* bias [[buffer(2)]],device uint* out [[buffer(3)]],device uint* rem [[buffer(4)]],device atomic_uint* failure [[buffer(5)]],constant uint4& p [[buffer(6)]],uint lane [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    uint tiles=(p.z+7)/8,row0=(group/tiles)*8,col0=(group%tiles)*8;
    threadgroup half left[4*8*128],right[4*8*128];
    threadgroup float partial[64];uint4 totals[2]={uint4(0),uint4(0)};
    for(uint from=0;from<p.y;from+=128) {
        uint live_left=0,live_right=0;
        for(uint i=lane;i<8*128;i+=32) {
            uint row=i/128,k=from+i%128;
            long a=row0+row<p.x && k<p.y ? long(int(x[(row0+row)*p.y+k])) : 0;
            long b=col0+row<p.z && k<p.y ? long(int(w[(col0+row)*p.y+k])) : 0;
            for(uint d=0;d<4;++d) {
                int av=d==3 ? int(a) : int((a+128)&255)-128;
                int bv=d==3 ? int(b) : int((b+128)&255)-128;
                left[d*1024+i]=half(av);right[d*1024+i]=half(bv);
                live_left|=uint(av!=0)<<d;live_right|=uint(bv!=0)<<d;
                a=(a-av)/256;b=(b-bv)/256;
            }
        }
        live_left=simd_or(live_left);live_right=simd_or(live_right);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint da=0;da<4;++da) for(uint db=0;db<4;++db) {
            if(!(live_left&(1u<<da)) || !(live_right&(1u<<db))) continue;
            simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8,8>(0.0f);
            for(uint k=0;k<128;k+=8) {
                simdgroup_half8x8 a,b;
                simdgroup_load(a,left+da*1024+k,128);
                simdgroup_load(b,right+db*1024+k,128,ulong2(0),true);
                simdgroup_multiply_accumulate(sum,a,b,sum);
            }
            simdgroup_store(sum,partial,8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=0;j<2;++j) totals[j]=add_shifted(totals[j],int(partial[lane+32*j]),8*(da+db));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=0;j<2;++j) {
        uint at=lane+32*j,row=row0+at/8,col=col0+at%8;
        if(row<p.x && col<p.z) finish_projection(totals[j],int(bias[col]),p.w,out,rem,failure,row*p.z+col);
    }
}

// A public correction table defines the fixed-point activation. No Sin/Cos or
// general function evaluation is hidden inside this lookup.
kernel void activate_integer(device const uint* input [[buffer(0)]],device const uint* table [[buffer(1)]],device uint* output [[buffer(2)]],device uint* correction [[buffer(3)]],device atomic_uint* failure [[buffer(4)]],constant uint4& p [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x) return;
    long x=int(input[i]),at=clamp(x-long(int(p.z)),0l,long(p.y-1));
    long c=int(table[at]),y=max(x,0l)+c;
    if(y<long(-2147483647)-1 || y>2147483647l) atomic_store_explicit(failure,1u,memory_order_relaxed);
    output[i]=uint(int(y));correction[i]=uint(int(c));
}
kernel void combine_integer(device const uint* a [[buffer(0)]],device const uint* b [[buffer(1)]],device uint* output [[buffer(2)]],device uint* rem [[buffer(3)]],device atomic_uint* failure [[buffer(4)]],constant uint4& p [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x) return;
    long x=int(a[i]),y=int(b[i]),raw=p.z ? x*y : x+y,value=raw>>p.y;
    if(value<long(-2147483647)-1 || value>2147483647l) atomic_store_explicit(failure,1u,memory_order_relaxed);
    output[i]=uint(int(value));rem[i]=uint(ulong(raw)&((1ul<<p.y)-1));
}

kernel void range_onehot(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],device atomic_uint* failure [[buffer(2)]],constant Meta& meta [[buffer(3)]],constant uint4& p [[buffer(4)]],uint word [[thread_position_in_grid]]) {
    if(word>=(p.x*p.z+3)/4) return;
    uint packed=0;
    for(uint b=0;b<4;++b) {
        uint i=4*word+b;if(i>=p.x*p.z) break;
        uint cell=i/p.z,digit=i%p.z;
        uint4 coded=centered(original(in,meta,cell));
        if(p.w) {
            uint word=(p.y-1)/32,bit=(p.y-1)%32;ulong carry=1ul<<bit;
            for(uint j=word;j<4;++j) {carry+=coded[j];coded[j]=uint(carry);carry>>=32;}
        }
        for(uint j=0;j<4;++j) {
            if(p.y<=32*j ? coded[j]!=0 : p.y<32*(j+1) ? (coded[j]>>(p.y-32*j))!=0 : false)
                atomic_store_explicit(failure,1u,memory_order_relaxed);
        }
        uint at=digit<(p.y+3)/4 ? (coded[digit/8]>>(4*(digit%8)))&15u : 16;
        packed|=at<<(8*b);
    }
    out[word]=packed;
}

kernel void pad_matrix(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],constant Meta& meta [[buffer(2)]],constant uint4& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.w) return;
    uint row=i/p.z,col=i%p.z;bool live=row<p.x && col<p.y;
    if(meta.kind!=5 && meta.kind!=6) put_field(out,i,live ? original(in,meta,row*p.y+col) : F::zero());
    else out[i]=live ? in[row*p.y+col] : 0;
}
