#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using F = jolt::Fp128<0xffffa7f7u>;
constant uint TG = 128;
struct Meta { uint kind, len, base_round, reserved, period; };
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
inline uint sparse_bound(device const uint* data,uint count,uint index) {
    uint lo=0,hi=count;while(lo<hi) {uint mid=lo+(hi-lo)/2;if(data[4*count+mid]<index) lo=mid+1;else hi=mid;}return lo;
}
inline F field_power2(uint bit) {uint4 v=uint4(0);v[bit/32]=1u<<(bit%32);return F{v};}
inline F original(device const uint* data, Meta m, uint i) {
    if (i >= m.len) return F::zero();
    if(m.kind==38) {uint at=sparse_bound(data,m.period,i);return at<m.period && data[4*m.period+at]==i ? field_at(data,at) : F::zero();}
    if(m.kind==37) return field_at(data,i%m.reserved)*field_at(data,m.reserved+i/m.reserved);
    if(m.kind==19) return field_at(data,(i/m.period)*max(m.reserved>>16,1u)+(m.reserved&65535));
    if(m.kind==20) return field_at(data,i*m.period+m.reserved);
    if(m.kind==21) return field_at(data,i%m.period+m.reserved);
    if(m.kind==22) return F::from_i64(int(data[i%m.period]));
    if(m.kind==23) return F::from_u64(data[i%m.period]);
    if (m.kind == 0) return field_at(data, i+m.reserved);
    uint kind=m.kind&255u;
    if(kind>=10 && kind<=14) {
        long x=int(data[i]),lower=int(m.reserved),last=m.kind>>8;
        long v=kind==10 ? long(x>=0) : kind==11 ? (x<0 ? -x : x) : kind==12 ? clamp(x-lower,0l,last) : kind==13 ? max(lower-x,0l) : max(x-lower-last,0l);
        return F::from_i64(v);
    }
    if(m.kind==25) return F::from_i64(int(data[(i/(2*m.period))*m.period+i%m.period]));
    if(m.kind==26) return F::from_i64(int(data[i^m.period]));
    if(m.kind==33) {
        bool live=false;
        for(uint k=0;k<data[0];++k) {uint start=data[4+2*k],bits=data[5+2*k];live=live || (i>=start && i-start<(1u<<bits));}
        if(!live) return F::zero();
        F v=F::one();for(uint j=0;(1u<<j)<m.len;++j) {F tau=field_at(data,m.reserved+j);v=v*((i&(1u<<j)) ? tau : F::one()-tau);}return v;
    }
    if(m.kind==34 || m.kind==35) {
        if(i>=m.reserved) return F::zero();uint at=i+m.period;
        if(m.kind==34) return F::from_i64(digit_at(data,at));
        uint row=at/16;return F::from_u64(uint(((data[row/4]>>(8*(row%4)))&255)==at%16));
    }
    if(m.kind==32) return -F::from_u64((data[i/32]>>(i%32))&1u);
    if(m.kind==31) {
        if(i>=m.period) return F::zero();
        if(m.reserved==1) return F::from_i64(digit_at(data,i));
        uint row=i/16;return F::from_u64(uint(((data[row/4]>>(8*(row%4)))&255)==i%16));
    }
    if(m.kind==30) {
        uint degree=data[1],depth=data[2],lo=data[3],hi=data[4];
        for(uint s=0;s<data[0];++s) {
            uint start=data[8+4*s],len=data[9+4*s];
            if(i>=start && i-start<len) {
                uint local=i-start,digit=(local/degree)%depth,physical=data[10+4*s]+(local/(degree*depth))*degree+local%degree;
                return field_at(data,m.reserved+physical%lo)*field_at(data,m.reserved+lo+physical/lo)*field_at(data,m.reserved+lo+hi+digit);
            }
        }
        return F::zero();
    }
    if(m.kind==29) return i<m.period ? field_at(data,i+m.reserved) : F::zero();
    if(m.kind==28) {
        long d=digit_at(data,i);F y=F::from_i64(d*(d+1)),product=F::one();uint start=m.reserved&65535,count=m.reserved>>16;
        for(uint k=start;k<start+count;++k) product=product*(y-F::from_u64(ulong(k)*(k+1)));
        return product;
    }
    if(m.kind==27) return (i&(1u<<m.reserved)) ? F::one() : -F::one();
    if(m.kind==24) return F::from_u64(uint(i%m.period<=m.reserved+i/m.period));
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
    if(m.kind==38) {
        uint start=index<<round,end=(index+1)<<round;F sum=F::zero();
        for(uint k=sparse_bound(data,m.period,start);k<m.period;++k) {uint at=data[4*m.period+k];if(at>=end) break;F w=F::one();for(uint j=0;j<round;++j) w=w*((at&(1u<<j)) ? challenges[j] : F::one()-challenges[j]);sum=sum+w*field_at(data,k);}return sum;
    }
    if(m.kind==37) {
        uint bits=ctz(m.reserved);F low=F::one();
        for(uint j=0;j<bits;++j) {F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);low=low*(F::one()-x+x*field_at(data,1u<<j));}
        if(round<=bits) return low*field_at(data,m.reserved+(index>>(bits-round)));
        uint extra=round-bits;F high=F::zero();
        for(uint k=0;k<(1u<<extra);++k) {F w=F::one();for(uint j=0;j<extra;++j) w=w*((k&(1u<<j)) ? challenges[bits+j] : F::one()-challenges[bits+j]);high=high+w*field_at(data,m.reserved+(index<<extra)+k);}
        return low*high;
    }
    if(m.kind==33) {
        F sum=F::zero();
        for(uint k=0;k<data[0];++k) {
            uint start=data[4+2*k],free_bits=data[5+2*k];F term=F::one();
            for(uint j=0;(1u<<j)<m.len;++j) {
                F tau=field_at(data,m.reserved+j);
                if(j<round) {F r=challenges[j];term=term*(j<free_bits ? (F::one()-tau)*(F::one()-r)+tau*r : (start&(1u<<j)) ? tau*r : (F::one()-tau)*(F::one()-r));}
                else {bool bit=(index>>(j-round))&1; if(j>=free_bits && bit!=bool(start&(1u<<j))) {term=F::zero();break;}term=term*(bit ? tau : F::one()-tau);}
            }
            sum=sum+term;
        }
        return sum;
    }
    if(m.kind==27) {uint j=m.reserved;F x=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);return x+x-F::one();}
    if(m.kind==24) {
        uint key_bits=ctz(m.period),row_bits=ctz(m.len/m.period);F equal=F::one(),less=F::zero();
        for(int k=int(key_bits)-1;k>=0;--k) {
            uint j=uint(k),r=key_bits+j;F key=j<round ? challenges[j] : F::from_u64((index>>(j-round))&1);
            F row=j<row_bits ? (r<round ? challenges[r] : F::from_u64((index>>(r-round))&1)) : F::from_u64((m.reserved>>j)&1);
            less=less+equal*row*(F::one()-key);equal=equal*((F::one()-row)*(F::one()-key)+row*key);
        }
        return less+equal;
    }
    if(m.kind==19) {
        uint bits=ctz(m.period);
        if(round<=bits) return field_at(data,(index>>(bits-round))*max(m.reserved>>16,1u)+(m.reserved&65535));
        uint extra=round-bits;F sum=F::zero();
        for(uint i=0;i<(1u<<extra);++i) {F w=F::one();for(uint j=0;j<extra;++j) w=w*((i&(1u<<j)) ? challenges[bits+j] : F::one()-challenges[bits+j]);sum=sum+w*field_at(data,(((index<<extra)|i)*max(m.reserved>>16,1u))+(m.reserved&65535));}
        return sum;
    }
    if((m.kind==21 || m.kind==22 || m.kind==23) && m.period==1) return original(data,m,0);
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
kernel void round_sum(INPUTS, device const Meta* meta [[buffer(12)]], device const Term* terms [[buffer(13)]], device const uint* challenges_words [[buffer(14)]], device F* out [[buffer(15)]], constant Params& p [[buffer(16)]], device uint* folded [[buffer(17)]], device const Meta* after [[buffer(18)]], uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    device const F* challenges=reinterpret_cast<device const F*>(challenges_words);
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
                uint count=after[c].period ? after[c].period : 2*p.len,offset=after[c].reserved;
                if(2*i<count) put_field(folded,offset+2*i,lo[c]);
                if(2*i+1<count) put_field(folded,offset+2*i+1,hi);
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
kernel void bind_columns(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant Meta& m [[buffer(2)]], device const uint* point_words [[buffer(3)]], constant uint2& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    device const F* point=reinterpret_cast<device const F*>(point_words);
    if(i<p.x) put_field(out,i,sample(in,m,i,point,p.y));
}
kernel void end_values(INPUTS, device const Meta* meta [[buffer(12)]], device const uint* point_words [[buffer(13)]], device F* out [[buffer(14)]], constant uint2& p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
    device const F* point=reinterpret_cast<device const F*>(point_words);
    POINTERS; if(i<p.x) out[i]=sample(columns[i],meta[i],0,point,p.y);
}
kernel void gram(INPUTS, device const Meta* meta [[buffer(12)]], device const Term* terms [[buffer(13)]], device const uint* point_words [[buffer(14)]], device F* out [[buffer(15)]], constant Params& p [[buffer(16)]], uint t [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    device const F* point=reinterpret_cast<device const F*>(point_words);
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
// Fuse a column tile's source transforms with all four public matrix rows.
// Witness FFTs stay in threadgroup memory; only reduced matrix products leave
// the group. This never allocates six expanded one-hot/source arrays.
struct CommitParams {uint degree,rows,columns,batches,tile,tiles,row_tiles,pad;};
kernel void commit_ntt(device const uint* input [[buffer(0)]],device const uint* key [[buffer(1)]],device uint* out [[buffer(2)]],device const uint* params [[buffer(3)]],device const uint* roots [[buffer(4)]],constant Meta& source [[buffer(5)]],constant CommitParams& p [[buffer(6)]],uint t [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    uint row_tile=group%p.row_tiles;group/=p.row_tiles;uint tile=group%p.tiles;group/=p.tiles;
    uint block=group%p.batches,prime=group/p.batches,n=p.degree,q=params[4*prime],root_offset=prime*4*n;
    ulong sum[8];for(uint j=0;j<8;++j) sum[j]=0;
    threadgroup uint data[1024];uint from=tile*p.tile,end=min(from+p.tile,p.columns);
    for(uint col=from;col<end;++col) {
        for(uint k=0;k<2;++k) {
            uint i=2*t+k,rev=reverse_bits(i)>>(32-ctz(n)),index=(block*p.columns+col)*n+rev,value;
            uint kind=source.kind==31 ? source.reserved : source.kind;
            if(source.kind==31 && index>=source.period) value=0;
            else if(kind==32) value=((input[index/32]>>(index%32))&1u) ? q-1 : 0;
            else if(kind==1 || kind==36) {
                uint at=index;
                if(kind==36) {uint ring=index/n;at=((ring/(17*p.columns)*p.columns+ring%p.columns)*17+(ring/p.columns)%17)*n+rev;}
                int d=digit_at(input,at);value=d<0 ? q-uint(-d) : uint(d);
            }
            else {uint row=index/16;value=uint(((input[row/4]>>(8*(row%4)))&255)==index%16);}
            data[i]=uint(ulong(value)*roots[root_offset+rev]%q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint span=1;span<n;span*=2) {
            uint j=t%span,a=(t/span)*(2*span)+j,u=data[a],v=uint(ulong(data[a+span])*roots[root_offset+2*n+j*n/(2*span)]%q),s=u+v;
            data[a]=s>=q ? s-q : s;data[a+span]=u>=v ? u-v : u+q-v;threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for(uint row=0;row<4;++row) if(row_tile*4+row<p.rows) for(uint k=0;k<2;++k) {
            uint frequency=2*t+k,at=(((prime*p.rows+row_tile*4+row)*p.columns+col)*n+frequency);
            sum[2*row+k]+=ulong(key[at])*data[frequency];if(((col-from)&7)==7) sum[2*row+k]%=q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint row=0;row<4;++row) if(row_tile*4+row<p.rows) for(uint k=0;k<2;++k) {
        uint at=((((prime*p.batches+block)*p.tiles+tile)*p.rows+row_tile*4+row)*n+2*t+k);
        out[at]=uint(sum[2*row+k]%q);
    }
}
kernel void commit_reduce(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],device const uint* primes [[buffer(2)]],constant CommitParams& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=6*p.batches*p.rows*p.degree) return;
    uint frequency=i%p.degree,row=(i/p.degree)%p.rows,block=(i/(p.degree*p.rows))%p.batches,prime=i/(p.degree*p.rows*p.batches);
    ulong sum=0;for(uint tile=0;tile<p.tiles;++tile) sum+=in[((((prime*p.batches+block)*p.tiles+tile)*p.rows+row)*p.degree+frequency)];
    out[i]=uint(sum%primes[4*prime]);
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
struct CopyDigits {uint x,y,z,w,kind;};
kernel void copy_digits(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], constant CopyDigits& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint count=((p.y%4)+p.z+3)/4;
    if(i>=count) return;
    uint word=p.w+i, value=out[word];
    for(uint byte=0;byte<4;++byte) {
        uint position=4*word+byte;
        if(position>=p.y && position-p.y<p.z) {
            uint source=p.x+position-p.y;
            uint bits=p.kind==32 ? (((in[source/32]>>(source%32))&1u) ? 255u : 0u) : (in[source/4]>>(8*(source%4)))&255u;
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
    sum=add_shifted(sum,bias,bits);uint4 shifted;uint words=bits/32,sub=bits%32,extension=int(sum.w)<0 ? 0xffffffffu : 0;
    for(uint j=0;j<4;++j) {uint index=j+words,lo=index<4 ? sum[index] : extension,hi=index+1<4 ? sum[index+1] : extension;shifted[j]=sub ? (lo>>sub)|(hi<<(32-sub)) : lo;}
    uint sign=int(shifted.x)<0 ? 0xffffffffu : 0;
    if(shifted.y!=sign || shifted.z!=sign || shifted.w!=sign) atomic_store_explicit(failure,1u,memory_order_relaxed);
    out[i]=shifted.x;ulong remainder=(ulong(sum.x)|(ulong(sum.y)<<32))&((1ul<<bits)-1);
    if(bits<=32) rem[i]=uint(remainder);else put_field(rem,i,F::from_u64(remainder));
}
struct ProjectionParams {uint rows,width,outputs,bits,factor,causal;};
inline uint4 multiply_small(uint4 value,uint factor) {ulong carry=0;for(uint j=0;j<4;++j) {carry+=ulong(value[j])*factor;value[j]=uint(carry);carry>>=32;}return value;}
kernel void project_matrix(device const uint* x [[buffer(0)]],device const uint* w [[buffer(1)]],device const uint* bias [[buffer(2)]],device uint* out [[buffer(3)]],device uint* rem [[buffer(4)]],device atomic_uint* failure [[buffer(5)]],constant ProjectionParams& p [[buffer(6)]],uint lane [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    uint tiles=(p.outputs+7)/8,row0=(group/tiles)*8,col0=(group%tiles)*8;
    threadgroup half left[4*8*128],right[4*8*128];
    threadgroup float partial[64];uint4 totals[2]={uint4(0),uint4(0)};
    for(uint from=0;from<p.width;from+=128) {
        uint live_left=0,live_right=0;
        for(uint i=lane;i<8*128;i+=32) {
            uint row=i/128,k=from+i%128;
            long a=row0+row<p.rows && k<p.width ? long(int(x[(row0+row)*p.width+k])) : 0;
            long b=col0+row<p.outputs && k<p.width ? long(int(w[(col0+row)*p.width+k])) : 0;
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
        if(row<p.rows && col<p.outputs) finish_projection(multiply_small(totals[j],p.factor),int(bias[col]),p.bits,out,rem,failure,row*p.outputs+col);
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

struct NormParams {uint rows,width,bits,centered,epsilon_low,epsilon_high,pad0,pad1;};
inline uint4 div_small(uint4 value,uint divisor,thread uint& remainder) {
    ulong r=0;for(int j=3;j>=0;--j) {ulong v=(r<<32)|value[j];value[j]=uint(v/divisor);r=v%divisor;}
    remainder=uint(r);return value;
}
inline uint4 square_u64(ulong value) {ulong lo=value*value,hi=mulhi(value,value);return uint4(uint(lo),uint(lo>>32),uint(hi),uint(hi>>32));}
inline bool less_equal(uint4 a,uint4 b) {for(int j=3;j>=0;--j) if(a[j]!=b[j]) return a[j]<b[j];return true;}
inline ulong sqrt_variance(uint4 value) {
    ulong root=0;for(int j=32;j>=0;--j) {ulong candidate=root|(1ul<<uint(j));if(less_equal(square_u64(candidate),value)) root=candidate;}
    return root;
}
kernel void norm_statistics(device const uint* input [[buffer(0)]],device uint* statistics [[buffer(1)]],constant NormParams& p [[buffer(2)]],uint t [[thread_index_in_threadgroup]],uint row [[threadgroup_position_in_grid]]) {
    threadgroup long sums[128];threadgroup F squares[128];threadgroup long mean;
    long sum=0;for(uint k=t;k<p.width;k+=TG) sum+=long(int(input[row*p.width+k]));
    sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {if(t<s) sums[t]+=sums[t+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(t==0) {
        long value=p.centered ? sums[0] : 0;mean=value/long(p.width);long rem=value%long(p.width);
        if(rem<0) {--mean;rem+=p.width;}
        put_field(statistics,row*9+6,F::from_i64(mean));put_field(statistics,row*9+7,F::from_i64(rem));
        put_field(statistics,row*9+8,F::from_i64(long(p.width)-1-rem));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    F square=F::zero();for(uint k=t;k<p.width;k+=TG) {long x=long(int(input[row*p.width+k]))-mean;ulong a=x<0 ? ulong(-x) : ulong(x);square=square+F{square_u64(a)};}
    squares[t]=square;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {if(t<s) squares[t]=squares[t]+squares[t+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(t==0) {
        uint rem;F variance=F{div_small(squares[0].limb,p.width,rem)}+F::from_u64(ulong(p.epsilon_low)|(ulong(p.epsilon_high)<<32));
        ulong root=sqrt_variance(variance.limb);F error=variance-F{square_u64(root)};
        put_field(statistics,row*9,variance);put_field(statistics,row*9+1,F::from_u64(rem));
        put_field(statistics,row*9+2,F::from_u64(p.width-1-rem));put_field(statistics,row*9+3,F::from_u64(root));
        put_field(statistics,row*9+4,error);put_field(statistics,row*9+5,F::from_u64(2*root)-error);
    }
}
inline uint4 signed_product64_32(long a,int b) {
    bool negative=(a<0)!=(b<0);ulong x=a<0 ? ulong(-a) : ulong(a),y=b<0 ? ulong(-long(b)) : ulong(b);
    ulong lo=x*y,hi=mulhi(x,y);uint4 out=uint4(uint(lo),uint(lo>>32),uint(hi),uint(hi>>32));
    if(negative) {out=~out;ulong c=1;for(uint j=0;j<4;++j) {c+=out[j];out[j]=uint(c);c>>=32;}}
    return out;
}
kernel void normalize_integer(device const uint* input [[buffer(0)]],device const uint* gain [[buffer(1)]],device const uint* bias [[buffer(2)]],device const uint* statistics [[buffer(3)]],device uint* output [[buffer(4)]],device uint* quotient [[buffer(5)]],device uint* division_rem [[buffer(6)]],device uint* scale_rem [[buffer(7)]],device atomic_uint* failure [[buffer(8)]],constant NormParams& p [[buffer(9)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.rows*p.width) return;uint row=i/p.width,col=i%p.width;
    long mean=int(centered(field_at(statistics,row*9+6)).x);F r=field_at(statistics,row*9+3);long root=long(ulong(r.limb.x)|(ulong(r.limb.y)<<32));
    long raw=(long(int(input[i]))-mean)*long(1ul<<p.bits),q=raw/root,rem=raw%root;
    if(rem<0) {--q;rem+=root;}
    put_field(quotient,i,F::from_i64(q));put_field(division_rem,i,F::from_i64(rem));
    finish_projection(signed_product64_32(q,int(gain[col])),int(bias[col]),p.bits,output,scale_rem,failure,i);
}

kernel void copy_model_rows(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],constant uint2& p [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<p.y) out[i]=in[p.x+i];}
kernel void transpose_integer(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],constant uint2& p [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<p.x*p.y) out[i]=in[(i%p.x)*p.y+i/p.x];}
struct SoftParams {uint rows,keys,start,table_len,limit,causal,pad0,pad1;};
kernel void softmax_integer(device const uint* score [[buffer(0)]],device const uint* probability_table [[buffer(1)]],device const uint* sum_table [[buffer(2)]],device uint* probability [[buffer(3)]],device uint* address [[buffer(4)]],device uint* statistics [[buffer(5)]],constant SoftParams& p [[buffer(6)]],uint t [[thread_index_in_threadgroup]],uint row [[threadgroup_position_in_grid]]) {
    uint live=p.causal ? min(p.keys,p.start+row+1) : p.keys;threadgroup int maximum[128];threadgroup ulong sums[128],earlier[128];
    int m=int(0x80000000u);for(uint j=t;j<live;j+=TG) m=max(m,int(score[row*p.keys+j]));maximum[t]=m;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {if(t<s) maximum[t]=max(maximum[t],maximum[t+s]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    long low=maximum[0],high=low+long(p.table_len-1);
    while(low<high) {
        long mid=low+(high-low)/2;ulong sum=0;
        for(uint j=t;j<live;j+=TG) sum+=sum_table[min(ulong(mid-long(int(score[row*p.keys+j]))),ulong(p.table_len-1))];
        sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint s=TG/2;s;s/=2) {if(t<s) sums[t]+=sums[t+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
        if(sums[0]<=p.limit) high=mid;else low=mid+1;threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ulong current=0,previous=0;
    for(uint j=t;j<p.keys;j+=TG) {
        uint at=row*p.keys+j;if(j>=live) {probability[at]=0;address[at]=0;continue;}
        long difference=low-long(int(score[at]));uint code=uint(min(difference,long(p.table_len-1)));
        probability[at]=probability_table[code];address[at]=code;current+=sum_table[code];
        previous+=difference==0 ? ulong(p.limit)+1 : sum_table[min(ulong(difference-1),ulong(p.table_len-1))];
    }
    sums[t]=current;earlier[t]=previous;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=TG/2;s;s/=2) {if(t<s) {sums[t]+=sums[t+s];earlier[t]+=earlier[t+s];}threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(t==0) {put_field(statistics,row*3,F::from_i64(low));put_field(statistics,row*3+1,F::from_u64(ulong(p.limit)-sums[0]));put_field(statistics,row*3+2,F::from_u64(earlier[0]-ulong(p.limit)-1));}
}
kernel void softmax_lookup(device const uint* index [[buffer(0)]],device const uint* p [[buffer(1)]],device const uint* s [[buffer(2)]],device const uint* before [[buffer(3)]],device uint* probability [[buffer(4)]],device uint* current [[buffer(5)]],device uint* previous [[buffer(6)]],constant uint2& shape [[buffer(7)]],uint i [[thread_position_in_grid]]) {if(i<shape.x) {uint at=min(index[i],shape.y-1);probability[i]=p[at];current[i]=s[at];previous[i]=before[at];}}
kernel void softmax_excess(device const uint* score [[buffer(0)]],device const uint* index [[buffer(1)]],device const uint* statistics [[buffer(2)]],device uint* out [[buffer(3)]],constant SoftParams& p [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    // Here table_len is the padded key stride; limit is the causal flag.
    uint stride=p.table_len,row=i/stride,key=i%stride;if(row>=p.rows) return;
    F value=F::zero();if(key<p.keys && (!p.limit || key<=p.start+row)) value=field_at(statistics,row*3)-F::from_i64(int(score[row*p.keys+key]))-F::from_u64(index[row*p.keys+key]);
    put_field(out,i,value);
}

kernel void embedding_integer(device const uint* table [[buffer(0)]],device const uint* ids [[buffer(1)]],device uint* out [[buffer(2)]],constant uint2& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {if(i<p.x*p.y) out[i]=table[ids[i/p.y]*p.y+i%p.y];}
kernel void rotary_integer(device const uint* input [[buffer(0)]],device const uint* cosine [[buffer(1)]],device const uint* sine [[buffer(2)]],device uint* output [[buffer(3)]],device uint* remainder [[buffer(4)]],device atomic_uint* failure [[buffer(5)]],constant uint4& p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x*p.y) return;uint halfw=p.y/2,table=(i/p.y)*halfw+i%halfw;
    long a=long(int(input[i]))*long(int(cosine[table])),b=long(int(input[i^halfw]))*long(int(sine[table]));
    uint4 raw=add_signed64(uint4(0),a);raw=add_signed64(raw,i%p.y<halfw ? -b : b);
    finish_projection(raw,0,p.z,output,remainder,failure,i);
}

kernel void head_slice(device const uint* source [[buffer(0)]],device uint* out [[buffer(1)]],constant uint4& p [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<p.x) out[i]=source[(i/p.z)*p.y+p.w+i%p.z];}
struct HeadStore {uint rows,stride,width,head,start;};
kernel void head_store(device const uint* source [[buffer(0)]],device uint* out [[buffer(1)]],constant HeadStore& p [[buffer(2)]],uint i [[thread_position_in_grid]]) {if(i<p.rows*p.width) out[(p.start+i/p.width)*p.stride+p.head+i%p.width]=source[i];}

struct ResponseParams {uint degree,positions,blocks,cap_low,cap_high,first,count,claims,source_len;};
kernel void fold_response(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],device const uint* offsets [[buffer(2)]],device const uint2* terms [[buffer(3)]],device atomic_uint* failure [[buffer(4)]],constant Meta& meta [[buffer(5)]],constant ResponseParams& p [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.positions*p.degree) return;uint position=i/p.degree,coefficient=i%p.degree;long sum=0;
    for(uint claim=0;claim<p.claims;++claim) for(uint block=p.first;block<p.first+p.count;++block) {
        uint challenge=claim*p.blocks+block;
        for(uint j=offsets[challenge];j<offsets[challenge+1];++j) {
            uint2 term=terms[j];bool wrap=coefficient<term.x;uint local=(block*p.positions+position)*p.degree+(coefficient+p.degree-term.x)%p.degree;
            if(local>=p.source_len) continue;uint at=claim*p.source_len+local;
            int value=meta.kind==1 ? digit_at(source,at) : int(((source[(at/16)/4]>>(8*((at/16)%4)))&255)==at%16);
            sum+=long(value)*long(int(term.y))*(wrap ? -1l : 1l);
        }
    }
    ulong magnitude=sum<0 ? ulong(-sum) : ulong(sum),cap=ulong(p.cap_low)|(ulong(p.cap_high)<<32);
    if(magnitude>cap) atomic_fetch_or_explicit(failure,1u,memory_order_relaxed);
    put_field(output,i,F::from_i64(sum));
}

struct OuterSlices {uint block_bytes,max_blocks,live_blocks,polynomials,bytes;};
kernel void slice_outer_digits(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],device const uint2* ranges [[buffer(2)]],constant OuterSlices& p [[buffer(3)]],uint word [[thread_position_in_grid]]) {
    uint i=word*4;if(i>=p.bytes) return;uint span=p.max_blocks*p.block_bytes,slice=i/(span*p.polynomials),local=i%(span*p.polynomials),poly=local/span,block=(local%span)/p.block_bytes;
    uint2 range=ranges[slice];output[word]=block<range.y ? source[((poly*p.live_blocks+range.x+block)*p.block_bytes+local%p.block_bytes)/4] : 0;
}

kernel void negative_binary(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],constant Meta& meta [[buffer(2)]],constant uint4& p [[buffer(3)]],uint word [[thread_position_in_grid]]) {
    if(word*32>=p.z) return;uint packed=0;
    for(uint b=0;b<32;++b) {uint i=word*32+b;if(i<p.y) {uint bit=i/p.x;F magnitude=-original(source,meta,i%p.x);packed|=((magnitude.limb[bit/32]>>(bit%32))&1u)<<b;}}
    output[word]=packed;
}

// Native T response: challenges lie in a subring embedded by the Rust driver.
kernel void fold_images(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],device const uint* offsets [[buffer(2)]],device const uint2* terms [[buffer(3)]],constant Meta& meta [[buffer(4)]],constant uint4& p [[buffer(5)]],device uint* quotient [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x*p.y) return;uint row=i/p.x,coefficient=i%p.x;F sum=F::zero(),high=F::zero();
    for(uint block=0;block<p.z;++block) for(uint j=offsets[block];j<offsets[block+1];++j) {
        uint2 term=terms[j];uint at=(block*p.y+row)*p.x+(coefficient+p.x-term.x)%p.x;
        F product=original(source,meta,at)*F::from_i64(int(term.y));if(coefficient<term.x) {sum=sum-product;high=high+product;} else sum=sum+product;
    }
    put_field(output,i,sum);put_field(quotient,i,high);
}

kernel void sum_blocks(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],constant Meta& meta [[buffer(2)]],constant uint2& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x) return;F sum=F::zero();for(uint b=0;b<p.y;++b) sum=sum+original(source,meta,b*p.x+i);put_field(output,i,sum);
}

struct PhysicalResponse {uint len,segments,degree,depth,basis;};
kernel void physical_response(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],device const packed_uint3* segments [[buffer(2)]],constant PhysicalResponse& p [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.len) return;
    for(uint s=0;s<p.segments;++s) {uint3 v=uint3(segments[s]);if(i>=v.y && i-v.y<v.z) {
        uint local=i-v.y,row=local/p.degree,coefficient=local%p.degree;F value=F::zero(),power=F::one();
        for(uint j=0;j<p.depth;++j) {value=value+F::from_i64(digit_at(source,v.x+(row*p.depth+j)*p.degree+coefficient))*power;power=power*F::from_u64(p.basis);}
        put_field(output,i,value);return;
    }}
}

// Recombine signed byte-plane products only after exact CRT reduction.
kernel void join_ring_planes(device const uint* source [[buffer(0)]],device uint* output [[buffer(1)]],constant uint2& p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i>=p.x) return;
    F sum=F::zero(),base=F::from_u64(256);uint block=i/p.y,coefficient=i%p.y;
    for(uint digit=17;digit>0;--digit) sum=sum*base+field_at(source,(block*17+digit-1)*p.y+coefficient);
    put_field(output,i,sum);
}

// Overwrite-mode Keccak duplex used by spongefish 0.8, not SHA3 padding.
struct DeviceState { ulong lane[25]; uint absorb, squeeze, error, reserved; };
struct DeviceRound { uint round,degree,columns,terms,len,rounds,equality,bits; };
constant ulong KECCAK_RC[24]={0x1ul,0x8082ul,0x800000000000808aul,0x8000000080008000ul,0x808bul,0x80000001ul,0x8000000080008081ul,0x8000000000008009ul,0x8aul,0x88ul,0x80008009ul,0x8000000aul,0x8000808bul,0x800000000000008bul,0x8000000000008089ul,0x8000000000008003ul,0x8000000000008002ul,0x8000000000000080ul,0x800aul,0x800000008000000aul,0x8000000080008081ul,0x8000000000008080ul,0x80000001ul,0x8000000080008008ul};
constant uint KECCAK_ROT[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
inline ulong rol64(ulong x,uint n) {return n ? (x<<n)|(x>>(64-n)) : x;}
inline void device_permute(thread DeviceState& s) {
    for(uint round=0;round<24;++round) {
        ulong c[5],d[5],b[25];
        #pragma unroll
        for(uint x=0;x<5;++x) c[x]=s.lane[x]^s.lane[x+5]^s.lane[x+10]^s.lane[x+15]^s.lane[x+20];
        #pragma unroll
        for(uint x=0;x<5;++x) d[x]=c[(x+4)%5]^rol64(c[(x+1)%5],1);
        #pragma unroll
        for(uint y=0;y<5;++y) {
            #pragma unroll
            for(uint x=0;x<5;++x) b[y+5*((2*x+3*y)%5)]=rol64(s.lane[x+5*y]^d[x],KECCAK_ROT[x+5*y]);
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
    s.squeeze=17;if(s.absorb==17) {device_permute(s);s.absorb=0;}s.lane[s.absorb++]=word;
}
inline ulong device_squeeze_word(thread DeviceState& s) {
    s.absorb=0;if(s.squeeze==17) {device_permute(s);s.squeeze=0;}return s.lane[s.squeeze++];
}
inline void device_absorb_field(thread DeviceState& s,F v) {
    device_absorb_word(s,ulong(v.limb.x)|(ulong(v.limb.y)<<32));device_absorb_word(s,ulong(v.limb.z)|(ulong(v.limb.w)<<32));
}
inline bool device_canonical(ulong low,ulong high) {return high!=0xfffffffffffffffful || low<0xffffffff00005809ul;}
inline F device_challenge(thread DeviceState& s) {
    ulong tape[4];for(uint i=0;i<4;++i) tape[i]=device_squeeze_word(s);
    for(uint i=0;i<2;++i) if(device_canonical(tape[2*i],tape[2*i+1])) return F{uint4(uint(tape[2*i]),uint(tape[2*i]>>32),uint(tape[2*i+1]),uint(tape[2*i+1]>>32))};
    s.error=3;return F::zero();
}
kernel void device_init(device DeviceState* state [[buffer(0)]],device const ulong* seed [[buffer(1)]],constant uint& count [[buffer(2)]],uint t [[thread_position_in_grid]]) {
    if(t) return;DeviceState s;for(uint i=0;i<25;++i) s.lane[i]=0;s.absorb=0;s.squeeze=17;s.error=0;s.reserved=0;
    for(uint i=0;i<count;++i) device_absorb_word(s,seed[i]);*state=s;
}
kernel void device_absorb(device DeviceState* state [[buffer(0)]],device const uint* source [[buffer(1)]],device F* wire [[buffer(2)]],constant Meta& m [[buffer(3)]],constant uint& send [[buffer(4)]],uint t [[thread_position_in_grid]]) {
    if(t || state->error) return;DeviceState s=*state;for(uint i=0;i<m.len;++i) {F v=original(source,m,i);device_absorb_field(s,v);if(send) wire[i]=v;}*state=s;
}
kernel void device_begin(device DeviceState* state [[buffer(0)]],device const uint* input [[buffer(1)]],constant Meta& m [[buffer(2)]],device uint* claim [[buffer(3)]],uint t [[thread_position_in_grid]]) {
    if(t || state->error) return;DeviceState s=*state;put_field(claim,0,original(input,m,0));device_absorb_field(s,field_at(claim,0));*state=s;
}
inline void prepare_device_round(device DeviceState* state,device const F* q,device uint* claim,device F* messages,device const uint* tau,DeviceRound p) {
    if(state->error) return;F sum=F::zero();for(uint j=1;j<=p.degree;++j) sum=sum+q[j];
    F expected=p.equality ? q[0]+field_at(tau,p.round)*sum : q[0]+q[0]+sum;
    if(any(expected.limb!=field_at(claim,0).limb)) {state->error=1;return;}
    DeviceState s=*state;for(uint j=0;j<p.degree;++j) {F v=q[p.equality ? j+1 : j==0 ? 0 : j+1];messages[p.round*p.degree+j]=v;device_absorb_field(s,v);}*state=s;
}
kernel void device_prepare(device DeviceState* state [[buffer(0)]],device const F* q [[buffer(1)]],device uint* claim [[buffer(2)]],device F* messages [[buffer(3)]],device const uint* tau [[buffer(4)]],constant DeviceRound& p [[buffer(5)]],uint t [[thread_position_in_grid]]) {
    if(t==0) prepare_device_round(state,q,claim,messages,tau,p);
}
// One cooperative group searches consecutive batches. Reduction selects the
// least nonce, including the final u64 candidate, exactly as Jolt's prover.
inline void grind_device_round(device DeviceState* state,device ulong* nonces,DeviceRound p,uint t,threadgroup ulong* candidates,threadgroup uint* found) {
    if(state->error) return;
    if(!p.bits) {if(t==0) nonces[p.round]=0;return;}
    ulong last=p.bits==57 ? ~0ul : (1ul<<(p.bits+7))-1,base=0;
    for(;;) {
        ulong nonce=base+t;bool valid=nonce>=base && nonce<=last;
        if(valid) {DeviceState s=*state;device_absorb_word(s,nonce);ulong check=device_squeeze_word(s);valid=(check&((1ul<<p.bits)-1))==0;}
        candidates[t]=valid ? nonce : ~0ul;found[t]=uint(valid);threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint step=TG/2;step;step/=2) {if(t<step) {candidates[t]=min(candidates[t],candidates[t+step]);found[t]|=found[t+step];}threadgroup_barrier(mem_flags::mem_threadgroup);}
        if(found[0]) {if(t==0) nonces[p.round]=candidates[0];break;}
        if(last-base<TG) {if(t==0) state->error=2;break;}base+=TG;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void device_grind(device DeviceState* state [[buffer(0)]],device ulong* nonces [[buffer(1)]],constant DeviceRound& p [[buffer(2)]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup ulong candidates[128];threadgroup uint found[128];grind_device_round(state,nonces,p,t,candidates,found);
}
inline void finish_device_round(device DeviceState* state,device const F* q,device uint* claim,device const ulong* nonces,device uint* point,DeviceRound p) {
    if(state->error) return;DeviceState s=*state;
    if(p.bits) {device_absorb_word(s,nonces[p.round]);if(device_squeeze_word(s)&((1ul<<p.bits)-1)) {s.error=2;*state=s;return;}}
    F r=device_challenge(s),value=q[p.degree];for(int j=int(p.degree)-1;j>=0;--j) value=value*r+q[j];put_field(point,p.round,r);put_field(claim,0,value);*state=s;
}
kernel void device_finish(device DeviceState* state [[buffer(0)]],device const F* q [[buffer(1)]],device uint* claim [[buffer(2)]],device const ulong* nonces [[buffer(3)]],device uint* point [[buffer(4)]],constant DeviceRound& p [[buffer(5)]],uint t [[thread_position_in_grid]]) {
    if(t==0) finish_device_round(state,q,claim,nonces,point,p);
}
// FlashProve's resident-tail execution pattern, with Akita's field, native
// compressed messages, fixed rejection tape, PoW and low-bit coordinate order.
kernel void device_tail(INPUTS,device const Meta* meta [[buffer(12)]],device const Term* terms [[buffer(13)]],device DeviceState* state [[buffer(14)]],device uint* point [[buffer(15)]],device uint* claim [[buffer(16)]],device F* q [[buffer(17)]],device F* messages [[buffer(18)]],device ulong* nonces [[buffer(19)]],device const uint* bits [[buffer(20)]],constant DeviceRound& initial [[buffer(21)]],device uint* terminal [[buffer(22)]],uint t [[thread_index_in_threadgroup]]) {
    POINTERS;if(state->error) return;
    threadgroup F table[1536];threadgroup F scratch[128];threadgroup ulong candidates[128];threadgroup uint found[128];
    for(uint i=t;i<initial.columns*initial.len;i+=TG) {uint c=i/initial.len;table[i]=initial.equality==c+1 ? F::one() : sample(columns[c],meta[c],i%initial.len,reinterpret_cast<device const F*>(point),initial.round);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint len=initial.len;
    for(uint round=initial.round;round<initial.rounds;++round) {
        DeviceRound p=initial;p.round=round;p.bits=bits[round];
        F total[6];for(uint j=0;j<6;++j) total[j]=F::zero();
        for(uint i=t;i<len/2;i+=TG) {
            F lo[12],delta[12],weight=F::one();
            for(uint c=0;c<p.columns;++c) {lo[c]=table[c*initial.len+2*i];delta[c]=table[c*initial.len+2*i+1]-lo[c];}
            if(p.equality) for(uint j=round+1;j<p.rounds;++j) {F tau=field_at(columns[p.equality-1],j);weight=weight*((i&(1u<<(j-round-1))) ? tau : F::one()-tau);}
            for(uint k=0;k<p.terms;++k) {
                F poly[6];for(uint j=0;j<6;++j) poly[j]=F::zero();poly[0]=terms[k].coefficient;
                for(uint f=0;f<terms[k].degree;++f) {uint c=terms[k].factors[f];for(int j=int(f)+1;j>=0;--j) poly[j]=poly[j]*lo[c]+(j>0 ? poly[j-1]*delta[c] : F::zero());}
                for(uint j=0;j<=p.degree;++j) total[j]=total[j]+weight*poly[j];
            }
        }
        for(uint j=0;j<=p.degree;++j) {
            scratch[t]=total[j];threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint step=TG/2;step;step/=2) {if(t<step) scratch[t]=scratch[t]+scratch[t+step];threadgroup_barrier(mem_flags::mem_threadgroup);}
            if(t==0) q[j]=scratch[0];threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        }
        if(t==0) prepare_device_round(state,q,claim,messages,columns[p.equality ? p.equality-1 : 0],p);
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        grind_device_round(state,nonces,p,t,candidates,found);
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        if(t==0) finish_device_round(state,q,claim,nonces,point,p);
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        if(state->error) return;
        F next[24];uint jobs=(len/2+TG-1)/TG;F r=field_at(point,round);
        for(uint job=0;job<jobs;++job) {uint i=job*TG+t;if(i<len/2) for(uint c=0;c<p.columns;++c) {F a=table[c*initial.len+2*i],b=table[c*initial.len+2*i+1];next[job*p.columns+c]=a+r*(b-a);}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint job=0;job<jobs;++job) {uint i=job*TG+t;if(i<len/2) for(uint c=0;c<p.columns;++c) table[c*initial.len+i]=next[job*p.columns+c];}
        threadgroup_barrier(mem_flags::mem_threadgroup);len/=2;
    }
    if(t<initial.columns) put_field(terminal,t,table[t*initial.len]);
    if(t==0) {F expected=F::zero();for(uint k=0;k<initial.terms;++k) {F value=terms[k].coefficient;for(uint f=0;f<terms[k].degree;++f) value=value*table[terms[k].factors[f]*initial.len];expected=expected+value;}if(any(expected.limb!=field_at(claim,0).limb)) state->error=4;}
}
kernel void device_words(device DeviceState* state [[buffer(0)]],device const ulong* words [[buffer(1)]],constant uint& count [[buffer(2)]],uint t [[thread_position_in_grid]]) {
    if(t || state->error) return;DeviceState s=*state;for(uint i=0;i<count;++i) device_absorb_word(s,words[i]);*state=s;
}
kernel void device_draw(device DeviceState* state [[buffer(0)]],device const ulong* nonce [[buffer(1)]],device uint* output [[buffer(2)]],constant DeviceRound& p [[buffer(3)]],constant uint2& shape [[buffer(4)]],uint t [[thread_position_in_grid]]) {
    if(t || state->error) return;DeviceState s=*state;
    if(p.bits) {device_absorb_word(s,nonce[0]);if(device_squeeze_word(s)&((1ul<<p.bits)-1)) {s.error=2;*state=s;return;}}
    uint accepted=0;for(uint i=0;i<shape.y;++i) {ulong lo=device_squeeze_word(s),hi=device_squeeze_word(s);if(device_canonical(lo,hi) && accepted<shape.x) {put_field(output,accepted,F{uint4(uint(lo),uint(lo>>32),uint(hi),uint(hi>>32))});++accepted;}}
    if(accepted!=shape.x) s.error=3;*state=s;
}
kernel void device_factors(device const uint* point [[buffer(0)]],constant Meta& m [[buffer(1)]],device F* output [[buffer(2)]],constant uint2& shape [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    uint low=1u<<shape.y,high=1u<<(shape.x-shape.y);if(i>=low+high) return;
    uint start=i<low ? 0 : shape.y,count=i<low ? shape.y : shape.x-shape.y,index=i<low ? i : i-low;F value=F::one();
    for(uint j=0;j<count;++j) {F r=original(point,m,start+j);value=value*((index&(1u<<j)) ? r : F::one()-r);}output[i]=value;
}
