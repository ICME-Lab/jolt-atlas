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
kernel void product_round(device const Pair *parts,device Pair *message,device ulong *chain,device F *coord,
                          constant uint &count,uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[128];
    Pair v={};
    for(uint i=lane;i<count;i+=128) v=combine(v,parts[i]);
    reduce(scratch,v,lane);
    if(!lane)*coord=absorb(chain,message,scratch[0]);
}
kernel void product_fold(device F *a,device F *b,device const ulong2 *chain,
                         constant uint &half_count,uint i [[thread_position_in_grid]]) {
    if(i>=half_count) return;
    F t=field_add(as_type<F>(chain[0]),F(0));
    a[i]=fold(a[i],a[i+half_count],t);
    b[i]=fold(b[i],b[i+half_count],t);
}
kernel void product_tail(device F *a, device F *b, device Pair *messages,
                         device ulong *chain,device F *coords, constant uint &count,
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Pair scratch[128];
    threadgroup F point;
    for(uint n=count,r=0;n>1;n>>=1,r++){
        uint h=n/2;
        Pair v={};
        for(uint i=lane;i<h;i+=128) v=combine(v,product(a[i],b[i],a[i+h],b[i+h]));
        reduce(scratch,v,lane);
        if(!lane){
            point=absorb(chain,messages+r,scratch[0]);
            coords[r]=point;
        }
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

// Every setup page starts a separate SHAKE256 stream. The serialized page
// number is the final eight bytes of the unpadded input.
kernel void setup_pages(device const uchar *prefix,device F *key,constant uint2 &shape,
                        uint page [[thread_position_in_grid]]) {
    uint pos=page*4096;
    if(pos>=shape.y) return;
    ulong state[25]={};
    uint cursor=0;
    for(uint i=0;i<shape.x+8;i++){
        uchar b=i<shape.x?prefix[i]:uchar(ulong(page)>>(8*(i-shape.x)));
        state[cursor/8]^=ulong(b)<<(8*(cursor%8));
        if(++cursor==136){permutation(state);cursor=0;}
    }
    state[cursor/8]^=0x1ful<<(8*(cursor%8));state[16]^=1ul<<63;
    uint word=17,end=min(shape.y,pos+4096);
    while(pos<end){
        ulong2 x;
        for(uint j=0;j<2;j++){
            if(word==17){permutation(state);word=0;}
            x[j]=state[word++];
        }
        F f=as_type<F>(x);
        if(any(f.yzw!=uint3(~0u)) || f.x<0u-delta) key[pos++]=f;
    }
}
struct Layout { uint polys,blocks,slices,ranks,cols,degree; };
// At most 2048 signed digits of magnitude four contribute to each limb.
inline F reduce_signed_limbs(long4 x) {
    F low;
    long carry=0;
    for(uint i=0;i<4;i++){
        long v=x[i]+carry;low[i]=uint(v);carry=v>>32;
    }
    ulong correction=ulong(abs(carry))*delta;
    F high=as_type<F>(ulong2(correction,0));
    low=field_add(low,F(0));
    return carry<0?field_sub(low,high):field_add(low,high);
}
// Each half-limb sum stays below 2048 * 4 * 65535, including wrap terms.
struct LimbSum {
    int4 lo,hi;
    void add(F v,int d) thread {
        lo+=int4(v&0xffffu)*d;hi+=int4(v>>16)*d;
    }
    F value() const thread {return reduce_signed_limbs(long4(lo)+long4(hi)*65536l);}
};
kernel void sparse_image(device const uchar *addresses,device const F *key,device F *images,
                         constant Layout &l,uint i [[thread_position_in_grid]]) {
    uint degree=l.degree, mask=degree-1,k=i%degree,rank=i/degree%l.ranks;
    uint group=i/(degree*l.ranks), per=l.blocks/l.slices;
    if(group>=l.polys*l.blocks) return;
    uint block=group%per+(group/(per*l.polys))*per,poly=group/per%l.polys;
    uint stride=l.cols*degree/16;
    LimbSum sum={};
    for(uint j=0;j<stride;j++){
        uint a=addresses[(poly*l.blocks+block)*stride+j];if(a==16) continue;
        uint term=j*16+a, exponent=term&mask;
        F v=key[rank*l.cols*degree+(term&~mask)+((k-exponent)&mask)];
        sum.add(v,k<exponent?-1:1);
    }
    images[i]=sum.value();
}
inline void write_balanced(F x,device char *dst,uint stride,uint bits=3,uint depth=43) {
    if(x.w>0x7fffffff||(x.w==0x7fffffff&&all(x.yz==~0u)&&x.x>0x80002c04)){
        uint carry=delta;for(uint i=0;i<4;i++){uint v=x[i]+carry;carry=v<x[i];x[i]=v;}
    }
    uint half_base=1u<<(bits-1);
    for(uint j=0;j<depth;j++){
        dst[j*stride]=char(int((x.x+half_base)&(2*half_base-1))-int(half_base));
        uint carry=half_base;for(uint i=0;i<4;i++){uint v=x[i]+carry;carry=v<x[i];x[i]=v;}
        x=F((x.xyz>>bits)|(x.yzw<<(32-bits)),uint(as_type<int>(x.w)>>bits));
    }
}
kernel void balanced_digits(device const F *images,device char *digits,constant uint &count,
                            uint i [[thread_position_in_grid]]) {
    if(i<count)write_balanced(images[i],digits+(i/128)*43*128+i%128,128);
}
kernel void outer_tiles(device const char *digits,device const F *key,device F *parts,
                        constant uint2 &shape,uint i [[thread_position_in_grid]]) {
    uint k=i%128,tile=i/128%shape.y,slice=i/(shape.y*128);
    uint start=tile*16;
    LimbSum low={},high={};
    for(uint ring=start;ring<min(start+16,shape.x);ring++){
        for(uint j=0;j<128;j++){
            int d=digits[(slice*shape.x+ring)*128+j];if(!d)continue;
            F v=key[ring*128+((k-j)&127)];
            if(k<j)high.add(v,d);else low.add(v,d);
        }
    }
    F wrap=high.value();parts[2*i]=field_sub(low.value(),wrap);parts[2*i+1]=wrap;
}
kernel void outer_sum(device const F *partial,device F *out,device F *quotient,constant uint2 &shape,
                      uint i [[thread_position_in_grid]]) {
    if(i>=shape.y*128)return;
    uint slice=i/128; F sum=0,high=0;
    for(uint t=0;t<shape.x;t++){
        uint j=2*((slice*shape.x+t)*128+i%128);
        sum=field_add(sum,partial[j]);high=field_add(high,partial[j+1]);
    }
    out[i]=sum;quotient[i]=high;
}
kernel void compress_bits(device const F *input,device const F *key,device F *out,device F *quotient,
                          constant uint2 &shape,uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]){
    uint degree=shape.y,mask=degree-1;
    F sum=0,high=0;
    for(uint j=lane;j<shape.x*128;j+=128){
        uint bit=j/shape.x;
        F neg=field_sub(F(0),input[j%shape.x]);
        if((neg[bit/32]>>(bit%32))&1){
            F v=key[(j&~mask)+((group-j)&mask)];
            bool wraps=group<(j&mask);
            sum=wraps?field_add(sum,v):field_sub(sum,v);
            if(wraps)high=field_sub(high,v);
        }
    }
    threadgroup Pair tmp[128];tmp[lane]={sum,high};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){
        if(lane<n)tmp[lane]=combine(tmp[lane],tmp[lane+n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane){out[group]=tmp[0].zero;quotient[group]=tmp[0].quadratic;}
}
kernel void sparse_at_point(device const uchar *addresses,device const F *column_eq,
                            device F *rows,constant Layout &l,uint i [[thread_position_in_grid]]){
    uint d=l.degree,group=i/d,k=i%d;
    if(group>=l.polys*l.blocks)return;
    F sum=0;
    for(uint c=0;c<l.cols;c++){
        uint addr=addresses[(group*l.cols+c)*(d/16)+k/16];
        if(addr==k%16)sum=field_add(sum,column_eq[c]);
    }
    rows[i]=sum;
}
kernel void eval_rows(device const F *rows,device const F *basis,device F *evals,
                      constant Layout &l,uint poly [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]){
    F sum=0;uint count=l.blocks*l.degree;
    for(uint i=lane;i<count;i+=128)sum=field_add(sum,times(rows[poly*count+i],basis[i]));
    threadgroup F tmp[128];tmp[lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){
        if(lane<n)tmp[lane]=field_add(tmp[lane],tmp[lane+n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane)evals[poly]=tmp[0];
}

inline long nearest(long x,ulong denominator) {
    ulong magnitude=abs(x);
    long rounded=long((magnitude+denominator/2)/denominator);
    return x<0?-rounded:rounded;
}
inline int activation(long x,device atomic_uint *error){
    if(abs(x)>=(1ul<<28)) atomic_store_explicit(error,1u,memory_order_relaxed);
    return int(clamp(x,-((1l<<28)-1),(1l<<28)-1));
}
kernel void load_q14(device const ushort *bf,device uchar *output,device atomic_uint *error,
                     constant uint2 &s,uint i [[thread_position_in_grid]]){
    if(i>=s.x)return;
    float f=round(as_type<float>(uint(bf[i])<<16)*16384.f);
    int limit=s.y==2?32768:(1<<28);
    if(!isfinite(f)||f<float(-limit)||f>=float(limit)){
        atomic_store_explicit(error,1u,memory_order_relaxed);return;
    }
    if(s.y==2)((device short*)output)[i]=short(f);
    else ((device int*)output)[i]=int(f);
}
kernel void embedding(device const short *table,device const uint *tokens,device int *out,
                      constant uint &width,uint i [[thread_position_in_grid]]){
    out[i]=table[tokens[i/width]*width+i%width];
}
inline void division_digits(long raw,ulong mass,int q,device uchar *dst){
    int posQ=q>0,negQ=q<0;
    long rem=as_type<long>(ulong(raw)-mass*ulong(q)),bound=long((mass-1)/2),even=1-long(mass%2);
    ulong4 v=ulong4(q-posQ+0xfffffff*negQ,0xfffffff*posQ-negQ-q,rem+bound+even*posQ,bound-rem+even*negQ);
    for(uint j=0;j<34;j++){uint col=j<7?0:j<14?1:j<24?2:3;dst[j]=(v[col]>>(4*(j<14?j%7:(j-14)%10)))&15;}
    dst[34]=posQ;dst[35]=negQ;dst[36]=1-posQ-negQ;
}
kernel void rms(device const int *x,device const int *w,device int *y,device atomic_uint *error,
                device uchar *digits,device F *records,device ulong *row_squares,device const uint *slots,constant uint3 &cfg,uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint width=cfg.x;threadgroup ulong sums[128],den;
    ulong sum=0;
    for(uint j=lane;j<width;j+=128){long v=x[row*width+j];sum+=ulong(v*v);}
    sums[lane]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=64;step;step/=2){
        if(lane<step){ulong a=sums[lane],b=sums[lane+step];sums[lane]=a+b;
            if(a+b<a)atomic_store_explicit(error,1u,memory_order_relaxed);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane){
        if(row<cfg.z)row_squares[row]=sums[0];
        ulong square=sums[0]/width+((sums[0]%width)>=width/2)+268;
        ulong root=ulong(sqrt(float(square)));
        while((root+1)*(root+1)<=square)root++;
        while(root*root>square)root--;
        den=root;if(cfg.y==1){records[row*35]=as_type<F>(ulong2(sums[0],0));records[row*35+34]=F(uint(root),0,0,0);}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<width;j+=128){
        int v=x[row*width+j];long raw=long(v)*w[j];int q=activation(nearest(raw,den),error);
        y[row*width+j]=q;
        if(cfg.y>=5 && row<cfg.z){
            uint heads=cfg.y==5?16:8,h=row%heads;
            device int *cell=(device int*)digits+((h/8)*(cfg.z/heads)+row/heads)*2056;
            if(j==0)cell[h%8?2048+h%8:0]=int(den);
            uint c=(h%8)*128+j;cell[1+2*c]=q;cell[2+2*c]=int(raw-long(den)*q);
        }
        if(cfg.y==3 && row<cfg.z){
            device int *archive=(device int*)digits+row*2056;
            if(!j)archive[0]=int(den);
            archive[1+2*j]=q;archive[2+2*j]=int(raw-long(den)*q);
        }
        if(cfg.y==4 && slots[row/16]!=0xffffffffu)division_digits(raw,den,q,digits+((slots[row/16]*16+row%16)*128+j)*37);
        if(cfg.y==2 && slots[row]!=0xffffffffu)division_digits(raw,den,q,digits+(slots[row]*width+j)*37);
        if(cfg.y==1){
            int sg=v<0,neg=sg^(w[j]<0);
            long l=raw-long(den)*q+long(den/2)-((den%2==0)&&neg);
            uint4 vals=uint4(v+0xfffffff*sg,q+0xfffffff*neg,l,long(den)-1-l);
            device uchar *dst=digits+(row*width+j)*80;
            for(uint a=0;a<4;a++)for(uint n=0;n<7;n++)dst[7*a+n]=(vals[a]>>(4*n))&15;
            dst[28]=sg;dst[29]=1-sg;
        }
    }
}
// Each group computes eight token rows and sixteen output channels.
template<bool dual>
inline void project_tile(device const int *x,device const short *w,device int *out,device atomic_uint *error,
    device int *remainder,uint4 s,uint group,uint lane,threadgroup int (&xx)[8][32],threadgroup short (&ww)[16][32],
    device const short *second,device int *up,threadgroup short (&uw)[16][32]){
    uint cols=s.z,inner=s.y,row0=(group/(cols/16))*8,col0=group%(cols/16)*16;
    uint row=row0+lane/16,col=col0+lane%16;

    long sum=0,su=0;
    for(uint k=0;k<inner;k+=32){
        for(uint j=lane;j<256;j+=128)xx[j/32][j%32]=row0+j/32<s.x?x[(row0+j/32)*inner+k+j%32]:0;
        for(uint j=lane;j<512;j+=128){uint at=(col0+j/32)*inner+k+j%32;ww[j/32][j%32]=w[at];if(dual)uw[j/32][j%32]=second[at];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<32;j++){int xj=xx[lane/16][j];sum+=long(xj)*ww[lane%16][j];if(dual)su+=long(xj)*uw[lane%16][j];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(row<s.x){
        int rounded=activation(nearest(sum,16384),error);
        if(dual){int u=activation(nearest(su,16384),error);up[row*cols+col]=u;if(s.w==2)((device short2*)remainder)[row*cols+col]=short2(sum-long(rounded)*16384,su-long(u)*16384);}
        else if(s.w==2)remainder[row*cols+col]=int(sum-long(rounded)*16384);
        if(s.w==1)((device long*)out)[row*cols+col]=sum;
        else out[row*cols+col]=rounded;
    }
}
kernel void q14_matmul(device const int *x,device const short *w,device int *out,
                       device atomic_uint *error,device int *remainder,constant uint4 &s,uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]){
    threadgroup int xx[8][32];threadgroup short ww[16][32];
    project_tile<false>(x,w,out,error,remainder,s,group,lane,xx,ww,w,out,ww);
}
kernel void gate_up_matmul(device const int *x,device const short *g,device const short *u,device int *gate,device int *up,
    device int *rem,device atomic_uint *error,constant uint4 &s,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup int xx[8][32];threadgroup short gg[16][32],uu[16][32];
    project_tile<true>(x,g,gate,error,rem,s,group,lane,xx,gg,u,up,uu);
}
inline void rounding_digits(int q,int r,device uchar *out);
kernel void rotate_qk(device const int *x,device const int2 *table,device atomic_uint *error,device int *dst,
                      device const uint *slots,device uchar *digits,constant uint4 &cfg,uint i [[thread_position_in_grid]]){
    uint col=i%64,base=i/64*128+col,row=i/(cfg.x*64);int2 cs=table[row*64+col];
    long a=x[base],b=x[base+64],lo=a*cs.x-b*cs.y,hi=b*cs.x+a*cs.y;
    int q=activation(nearest(lo,16384),error),v=activation(nearest(hi,16384),error);
    dst[base]=q;dst[base+64]=v;
    if(cfg.y==1 && slots[row]!=~0u){
        device uchar *out=digits+(slots[row]*2048+base%2048)*25;
        rounding_digits(q,int(lo-long(q)*16384),out);rounding_digits(v,int(hi-long(v)*16384),out+64*25);
    }else if(cfg.y==2 && row<cfg.z){
        uint channel=base%(128*cfg.x),c=channel%1024;
        device int *cell=((device int*)digits)+((channel/1024)*cfg.z+row)*2056;
        if(c==0)cell[0]=16384;
        cell[1+2*c]=q;cell[2+2*c]=int(lo-long(q)*16384);
        cell[1+2*(c+64)]=v;cell[2+2*(c+64)]=int(hi-long(v)*16384);
    }
}
kernel void causal_scores(device const int *q,device const int *k,device int *scores,device atomic_uint *error,
                          device const uint *selected,device short2 *remainders,device short2 *past,constant uint4 &cfg,
                          uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint row=group/16,head=group%16,slot=cfg.y?selected[row]:~0u;
    for(uint pos=lane;pos<=row;pos+=128){
        long dot=0;
        for(uint j=0;j<128;j++)dot+=long(q[group*128+j])*k[(pos*8+head/2)*128+j];
        long a=nearest(dot,16384),scaled=a*1448,b=nearest(scaled,16384);
        scores[group*cfg.x+pos]=activation(b,error);
        if(row<cfg.z)past[(8*row+head)*(row+1)+pos]=short2(dot-a*16384,scaled-b*16384);
        if(slot!=~0u)remainders[(slot*16+head)*cfg.y+pos]=short2(dot-a*16384,scaled-b*16384);
    }
}
kernel void weighted_values(device int *scores,device const int *v,device const uint *exp_table,
                            device int *out,device atomic_uint *error,device uint *gaps,device long2 *masses,device long *numerators,device ulong *row_stats,device const int *query,device const int *key,device int *rounds,constant uint4 &cfg,
                            uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint n=cfg.x,row=group/16,kv=group%16/2;device int *data=scores+group*n;
    threadgroup uint indices[128];threadgroup int maxima[128];threadgroup ulong totals[128];
    int best=INT_MIN;uint selected=row;
    for(uint i=lane;i<=row;i+=128){int score=data[i];if(score>best){best=score;selected=i;}}
    maxima[lane]=best;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=64;s;s/=2){if(lane<s)maxima[lane]=max(maxima[lane],maxima[lane+s]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(row<cfg.z){
        indices[lane]=best==maxima[0]?selected:row;threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint step=64;step;step/=2){if(lane<step)indices[lane]=min(indices[lane],indices[lane+step]);threadgroup_barrier(mem_flags::mem_threadgroup);}
        selected=indices[0];
        totals[lane]=as_type<ulong>(long(query[group*128+lane])*key[(selected*8+kv)*128+lane]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint step=64;step;step/=2){if(lane<step)totals[lane]+=totals[lane+step];threadgroup_barrier(mem_flags::mem_threadgroup);}
        if(!lane){
            row_stats[16*cfg.z+group]=totals[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ulong mass=0;uint planes=0;
    for(uint i=lane;i<=row;i+=128){
        uint gap=uint(maxima[0]-data[i]),addr=(gap+32)/64;
        uint p=addr<4096?exp_table[addr]:0;data[i]=int(p);mass+=p;
        if(cfg.w&&row<cfg.z){
            uint a=min(4096u,addr),low=gap-(a?64*a-32:0),high=(a==4096?2*0xfffffffu:64*a+31)-gap;
            for(uint d=0;d<8;d++){if((low>>(4*d))&15)planes|=1u<<d;if((high>>(4*d))&15)planes|=1u<<(8+d);}
        }
        if(row<cfg.y)gaps[(8*row+group%16)*(row+1)+i]=gap;
    }
    if(cfg.w&&row<cfg.z){planes=simd_or(planes);if(!(lane&31))atomic_fetch_or_explicit((device atomic_uint*)row_stats+cfg.w,planes,memory_order_relaxed);}
    totals[lane]=mass;threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint s=64;s;s/=2){if(lane<s)totals[lane]+=totals[lane+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
    long value=0;
    for(uint i=0;i<=row;i++){
        long term=long(data[i])*v[(i*8+kv)*128+lane];
        if((term>0 && value>LONG_MAX-term)||(term<0 && value<LONG_MIN-term)){atomic_store_explicit(error,1u,memory_order_relaxed);break;}
        value+=term;
    }
    if(!lane && row<cfg.z){
        row_stats[group]=(ulong(selected)<<48)|totals[0];

    }
    if(row<cfg.y){if(!lane)masses[group]=long2(totals[0],maxima[0]);numerators[group*128+lane]=value;}
    int q=activation(nearest(value,totals[0]),error);
    out[group*128+lane]=q;
    if(cfg.w && row<cfg.z){
        uint h=group%16,c=(h%8)*128+lane;
        device int *cell=rounds+((h/8)*cfg.z+row)*4112;
        cell[c]=q;((device long*)(cell+1024))[c]=as_type<long>(ulong(value)-ulong(q)*totals[0]);
        if(!lane)((device ulong*)(cell+3072))[h%8]=totals[0];
    }
}
kernel void residual(device const int *x,device const int *y,device int *out,device atomic_uint *error,
                     constant uint &unused,uint i [[thread_position_in_grid]]){
    out[i]=activation(long(x[i])+y[i],error);
}
inline int silu_value(int x,device const int *lut){
    int j=int(nearest(x,64));return j < -4096 ? 0 : j>4096 ? x : lut[j+4096];
}
kernel void gate_product(device const int *gate,device const int *up,device const int *lut,device atomic_uint *error,device int *out,
                         constant uint &unused,uint i [[thread_position_in_grid]]){
    int g=silu_value(gate[i],lut);
    out[i]=activation(nearest(long(g)*up[i],16384),error);
}
kernel void select_tokens(device const int *x,device const uint *positions,device int *out,
                          constant uint &width,uint i [[thread_position_in_grid]]){
    out[i]=x[positions[i/width]*width+i%width];
}
kernel void greedy_id(device const long *logits,device uint *ids,device int *scores,constant uint &vocab,
                      uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup ulong order[128];ulong best=0;
    for(uint i=lane;i<vocab;i+=128){
        uint score=as_type<uint>(int(nearest(logits[row*vocab+i],16384)))^0x80000000u;
        best=max(best,(ulong(score)<<32)|(~i));
    }
    order[lane]=best;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=64;s;s/=2){if(lane<s)order[lane]=max(order[lane],order[lane+s]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane){ids[row]=~uint(order[0]);scores[row]=as_type<int>(uint(order[0]>>32)^0x80000000u);}
}

// Eleven base-16 digits cover the difference of any two admitted raw Q14
// logits. One extra row per selection checks the winner's lower threshold.
// The sign and its complement are nibbles whose sum must be one.
// x and y use seven low nibbles plus a signed offset. L,H bracket the remainder.
struct NormWeights { F x,y,l,h,constantTerm,sign,complement,down[7],attention[7]; };
kernel void greedy_addresses(device const long *raw,device const uint *ids,device const int *scores,
                             device uchar *addresses,device atomic_uint *error,device const uchar *rounding,constant uint4 &s,
                             uint i [[thread_position_in_grid]]){
    uint element=(s.x+i)/11, digit=(s.x+i)%11,row=element/(s.z+1),token=element%(s.z+1);
    if(row>=s.y){uint j=s.x+i-s.y*(s.z+1)*11;addresses[i]=j<s.y*(702464+1152*s.w)?rounding[j]:16;return;}
    uint winner=ids[row];long y=scores[row];
    long diff;
    if(token==s.z){
        long lower=y*16384-8192+long(y<=0);
        diff=raw[row*s.z+winner]-lower;
    }else{
        long cap=y-long(token<winner);
        diff=cap*16384+8192-long(cap>=0)-raw[row*s.z+token];
    }
    if(diff<0 || ulong(diff)>=(1ul<<44))atomic_store_explicit(error,1u,memory_order_relaxed);
    addresses[i]=uchar((ulong(diff)>>(4*digit))&15);
}

struct Channel { ulong s[25]; uint inpos, outpos; };
inline void absorb_word(thread Channel &ch, ulong x) {
    if(ch.inpos==17){permutation(ch.s);ch.inpos=0;}
    ch.s[ch.inpos++]=x; ch.outpos=17;
}
inline ulong draw_word(thread Channel &ch) {
    if(ch.outpos==17){permutation(ch.s);ch.outpos=0;}
    ch.inpos=0; return ch.s[ch.outpos++];
}
// Bind the public instance and both device-produced images directly in the channel.
kernel void opening_bind(device const uchar *header, device const uchar *root,
    device const ulong *instance, device const ulong *point, device const ulong *values,
    device const ulong *evaluation, device Channel *state, constant uint4 &n,
    uint tid [[thread_position_in_grid]]) {
    if(tid) return;
    ulong digest[25]={}; uint at=0;
    for(uint i=0;i<n.x+256;i++){
        uchar byte=i<n.x?header[i]:root[i-n.x];
        digest[at/8]^=ulong(byte)<<(8*(at%8));
        if(++at==136){permutation(digest);at=0;}
    }
    digest[at/8]^=6ul<<(8*(at%8)); digest[16]^=1ul<<63; permutation(digest);
    Channel ch={}; ch.outpos=17;
    for(uint i=0;i<n.y;i++)absorb_word(ch,instance[i]);
    for(uint i=0;i<4;i++)absorb_word(ch,digest[i]);
    for(uint i=0;i<2*n.z;i++)absorb_word(ch,point[i]);
    for(uint i=0;i<2*n.w;i++)absorb_word(ch,values[i]);
    for(uint i=0;i<32;i++)absorb_word(ch,evaluation[i]);
    *state=ch;
}
inline uint grind(thread Channel &ch, uint bits, uint lane, threadgroup atomic_uint *winner) {
    if(!lane) atomic_store_explicit(winner,~0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask=(1u<<bits)-1;
    for(uint base=0;base<(128u<<bits);base+=128){
        Channel trial=ch; absorb_word(trial,base+lane);
        if(!(draw_word(trial)&mask)) atomic_fetch_min_explicit(winner,base+lane,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(atomic_load_explicit(winner,memory_order_relaxed)!=~0u) break;
    }
    uint win=atomic_load_explicit(winner,memory_order_relaxed);
    if(!lane && win!=~0u){absorb_word(ch,win);draw_word(ch);}
    return win;
}
kernel void opening_mix(device Channel *state, device uint *nonce, device F *weights,
    constant uint2 &cfg, uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint winner; Channel ch=*state;
    uint win=grind(ch,cfg.y,lane,&winner);
    if(lane)return; *nonce=win; if(win==~0u)return;
    uint accepted=0;
    for(uint k=0;k<=cfg.x;k++){
        ulong lo=draw_word(ch), hi=draw_word(ch);
        F f=as_type<F>(ulong2(lo,hi));
        if(accepted<cfg.x && (any(f.yzw!=~0u)||f.x<0u-delta))weights[accepted++]=f;
    }
    if(accepted!=cfg.x)*nonce=~0u;
    *state=ch;
}

kernel void fold_draw(device Channel *state, device uint *nonces, device ulong *bits,
    constant uint4 &cfg, uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint winner; Channel ch=*state;
    absorb_word(ch,cfg.z);
    uint win=cfg.x?grind(ch,cfg.x,lane,&winner):0;
    if(lane)return; nonces[1]=win; if(win==~0u)return;
    for(uint i=0;i<cfg.y;i++)bits[i]=draw_word(ch);
    *state=ch;
}
kernel void binomials(device F *table, constant uint2 &cfg, uint k [[thread_index_in_threadgroup]]) {
    threadgroup F row[32]; if(k<32)row[k]=F(k==0,0,0,0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=0;n<cfg.x;n++){
        F next={};
        if(k<=cfg.y){
            table[n*(cfg.y+1)+k]=row[k];
            next=k?field_add(row[k],row[k-1]):row[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(k<=cfg.y)row[k]=next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
inline bool at_most(F a,F b){
    for(int i=3;i>=0;i--)if(a[i]!=b[i])return a[i]<b[i];
    return true;
}
kernel void sparse_coins(device const ulong *bits, device const F *table, device short *out,
    constant uint4 &cfg, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x)return;
    uint start=i*(cfg.z+cfg.w); F rank={};
    for(uint j=0;j<cfg.w;j++){
        uint bit=start+cfg.z+j;
        rank[j/32]|=uint((bits[bit/64]>>(bit%64))&1)<<(j%32);
    }
    uint high=cfg.y;
    for(uint k=cfg.z;k;k--){
        uint low=k-1, end=high;
        while(low+1<end){uint mid=(low+end)/2;
            if(at_most(table[mid*(cfg.z+1)+k],rank)) low=mid;else end=mid;
        }
        rank=field_sub(rank,table[low*(cfg.z+1)+k]);high=low;
        uint bit=start+k-1;
        out[i*cfg.z+k-1]=(bits[bit/64]>>(bit%64)&1)?-short(low+1):short(low+1);
    }
}

// One group owns one response ring; accumulate rotations before balanced decomposition.
kernel void root_response(device const uchar *addresses,device const short *coins,
    device char *digits,device int *coefficients,device atomic_uint *error,constant Layout &l,
    uint ring [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint chunk=ring/l.cols, col=ring%l.cols, d=l.degree, terms=d==512?19:31, depth=d==512?2:3;
    threadgroup atomic_int z[512];
    for(uint k=lane;k<d;k+=128)atomic_store_explicit(z+k,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start=chunk*l.blocks/8,end=(chunk+1)*l.blocks/8;
    for(uint b=start;b<end;b++)for(uint j=lane;j<l.polys*d/16;j+=128){
        uint group=(j/(d/16))*l.blocks+b, row=j%(d/16);
        uint a=addresses[(group*l.cols+col)*(d/16)+row];
        if(a==16)continue;
        for(uint t=0;t<terms;t++){
            short coin=coins[group*terms+t];uint k=row*16+a+abs(coin)-1;
            int sign=(coin<0)!=(k>=d)?-1:1;
            atomic_fetch_add_explicit(z+(k&(d-1)),sign,memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=lane;k<d;k+=128){
        int x=atomic_load_explicit(z+k,memory_order_relaxed);
        if(start!=end) coefficients[(start*l.cols+col)*d+k]=x;
        for(uint level=0;level<depth;level++){
            int digit=((x+4)&7)-4;
            digits[(ring*depth+level)*d+k]=char(digit);x=(x-digit)/8;
        }
        if(x)atomic_store_explicit(error,1u,memory_order_relaxed);
    }
}
// High coefficients of c*f for packing, and c*(A*f)-A*z for the inner relation.
kernel void fold_quotients(device const short *coins,device const F *rows,
    device const F *images,device const F *key,device const int *z,device F *out,
    constant Layout &l,uint index [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint d=l.degree,k=index%d,role=index/d,terms=d==512?19:31,per=l.blocks/l.slices;
    F sum=0;
    for(uint j=lane;j<l.polys*l.blocks*terms;j+=128){
        short coin=coins[j]; uint shift=abs(coin)-1;
        if(shift<=k)continue;
        uint g=j/terms,b=g%l.blocks,poly=g/l.blocks;
        uint offset=d+k-shift;
        uint physical=(b/per*l.polys+poly)*per+b%per;
        F v=role?images[(physical*l.ranks+role-1)*d+offset]:rows[g*d+offset];
        sum=coin<0?field_sub(sum,v):field_add(sum,v);
    }
    if(role)for(uint j=lane;j<l.cols*d;j+=128){
        uint exp=j%d;if(exp<=k)continue;
        int coeff=0;for(uint b=0;b<l.blocks;b++)coeff+=z[b*l.cols*d+j];
        if(!coeff)continue;
        F v=scale_word(key[((role-1)*l.cols+j/d)*d+d+k-exp],abs(coeff));
        sum=coeff>0?field_sub(sum,v):field_add(sum,v);
    }
    threadgroup F tmp[128];tmp[lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){
        if(lane<n)tmp[lane]=field_add(tmp[lane],tmp[lane+n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane)out[index]=tmp[0];
}

kernel void successor_witness(device const uint *spans,device const char *z,device const F *rows,
    device const F *images,device const F *quotients,device const F *root,device const F *opening,
    device char *out,constant uint4 &cfg,uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint lo=0,hi=cfg.x;
    while(lo+1<hi){uint mid=(lo+hi)/2;if(spans[6*mid]<=group)lo=mid;else hi=mid;}
    device const uint *span=spans+6*lo;
    uint i=(group-span[0])*128+lane, kind=span[1],source=span[2]+i,n=span[3],ring=span[4];
    if(i>=n)return;
    device char *dst=out+span[5];
    if(kind<2){dst[i]=kind?z[source]:0;return;}
    F v=kind==2?rows[source]:kind==3?images[source]:kind==4?quotients[source]:
        (kind==5||kind==7)?root[source]:opening[source];
    if(kind>=7){
        F neg=field_sub(F(0),v);
        for(uint j=0;j<128;j++)dst[j*n+i]=-char((neg[j/32]>>(j%32))&1);
        return;
    }
    write_balanced(v,dst+(i/ring)*cfg.z*ring+i%ring,ring,cfg.y,cfg.z);
}

// 2048 signed bytes times a 12-bit limb fit in an i32 (2048 * 128 * 4095).
struct ByteDot {
    int4 low,middle,high;
    void add(F value,int digit) thread {
        low+=int4(value&4095u)*digit;
        middle+=int4((value>>12)&4095u)*digit;
        high+=int4(value>>24)*digit;
    }
    F value() const thread {
        return reduce_signed_limbs(long4(low)+long4(middle)*4096l+long4(high)*16777216l);
    }
};
struct MatrixProduct { uint degree, columns, ranks, blocks, live; };
kernel void matrix_tiles(device const char *src,device const F *key,device F *parts,
    constant MatrixProduct &p,uint i [[thread_position_in_grid]]) {
    uint d=p.degree,tiles=(p.columns+15)/16,k=i%d,tile=i/d%tiles;
    uint output=i/(tiles*d),rank=output%p.ranks,block=output/p.ranks;
    if(block>=p.blocks)return;
    ByteDot low={},high={};
    for(uint c=tile*16;c<min(p.columns,tile*16+16);c++){
        uint base=(block*p.columns+c)*d;if(base>=(p.live&0x7fffffffu))break;
        for(uint j=0;j<d;j++){
            int digit=src[base+j];if(!digit)continue;
            F v=key[(rank*p.columns+c)*d+((k-j)&(d-1))];
            if(k<j)high.add(v,digit);else low.add(v,digit);
        }
    }
    F wrap=high.value();parts[i]=field_sub(low.value(),wrap);
    if(p.live>>31)parts[p.blocks*p.ranks*d*tiles+i]=wrap;
}
kernel void matrix_sum(device const F *parts,device F *image,constant MatrixProduct &p,
    uint i [[thread_position_in_grid]]) {
    uint d=p.degree,tiles=(p.columns+15)/16,g=i/d;if(g>=p.ranks*p.blocks)return;
    F acc=0; for(uint t=0;t<tiles;t++)acc=field_add(acc,parts[(g*tiles+t)*d+i%d]);
    if(p.live>>31){
        uint n=p.blocks*p.ranks*d;image[n+48+i]=acc;
        F high=0;for(uint t=0;t<tiles;t++)high=field_add(high,parts[n*tiles+(g*tiles+t)*d+i%d]);
        image[i]=high;
    }else image[i]=acc;
}
kernel void successor_decompose(device const F *image,device char *digits,constant uint4 &p,
    uint i [[thread_position_in_grid]]){
    if(i<p.x)write_balanced(image[i],digits+(i/p.y)*p.w*p.y+i%p.y,p.y,p.z,p.w);
}

kernel void channel_fields(device Channel *state,device const ulong *fields,constant uint &n,
    uint i [[thread_position_in_grid]]) {
    if(i)return;
    Channel ch=*state;for(uint j=0;j<n*2;j++)absorb_word(ch,fields[j]);*state=ch;
}

// Heap levels store equality weights for successively longer prefixes of high bits.
kernel void range_basis(device const F *points,device F *table,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint rounds=cfg.x,low=rounds/2,hi_count=2u<<(rounds-low),node=i<hi_count?i:i-hi_count;
    if(!node||i>=hi_count+(2u<<low))return;
    uint bit=i<hi_count?rounds:low;
    F weight=F(1,0,0,0);
    for(uint mask=(1u<<(31-clz(node)))>>1;mask;mask>>=1){
        uint j=(--bit+rounds-cfg.y)%rounds;F r=points[j];
        weight=times(weight,(node&mask)?r:field_sub(F(1,0,0,0),r));
    }
    table[i]=weight;
}
struct Quartic {F a,b,c,d;};
inline Quartic plus4(Quartic u,Quartic v){
    return {field_add(u.a,v.a),field_add(u.b,v.b),field_add(u.c,v.c),field_add(u.d,v.d)};
}
inline F word(uint v){return F(v,0,0,0);}
inline F signed_scale(F v,int k){F x=scale_word(v,abs(k));return k<0?field_sub(F(0),x):x;}
inline int digit_image(device const char *digits,uint i,uint n){
    int d=i<n?digits[i]:0;return d*(d+1);
}
inline void sum4(threadgroup Quartic *sh,Quartic v,uint lane){
    sh[lane]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){
        if(lane<n)sh[lane]=plus4(sh[lane],sh[lane+n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Coefficients of P(a+bX), P(y)=y(y-2)(y-6)(y-12), excluding its constant.
kernel void range_terms(device const char *digits,device const F *bound,device const F *table,
    device Quartic *parts,constant uint4 &cfg,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint pairs=cfg.x,high=1u<<(cfg.y-cfg.y/2),low=max(1u,pairs/high);
    Quartic sum={};
    for(uint i=group*512+lane;i<min(pairs,(group+1)*512);i+=128){
        int a=0,b=0;F x=0,delta_y=0;
        if(cfg.z==0){
            a=digit_image(digits,2*i,cfg.w); b=digit_image(digits,2*i+1,cfg.w)-a;
            if(!b)continue;
        }else{
            x=bound[2*i];delta_y=field_sub(bound[2*i+1],x);
            if(all(delta_y==0u))continue;
        }
        F w=table[min(high,pairs)+i/low];
        if(low>1)w=times(w,table[2*high+low+i%low]);
        Quartic v;
        if(!cfg.z){
            int b2=b*b;
            v={signed_scale(w,b*(((4*a-60)*a+216)*a-144)),signed_scale(w,b2*((6*a-60)*a+108)),
               signed_scale(w,b2*b*(4*a-20)),signed_scale(w,b2*b2)};
        }else{
            F u=times(w,delta_y);
            v.a=times(u,field_sub(times(x,field_add(times(x,field_sub(scale_word(x,4),word(60))),word(216))),word(144)));
            u=times(u,delta_y);
            v.b=times(u,field_add(times(x,field_sub(scale_word(x,6),word(60))),word(108)));
            u=times(u,delta_y);
            v.c=times(u,field_sub(scale_word(x,4),word(20)));
            v.d=times(u,delta_y);
        }
        sum=plus4(sum,v);
    }
    threadgroup Quartic tmp[128];sum4(tmp,sum,lane);if(!lane)parts[group]=tmp[0];
}
kernel void range_message(device const Quartic *parts,device Quartic *message,constant uint &n,
    uint lane [[thread_index_in_threadgroup]]){
    Quartic sum={};for(uint j=lane;j<n;j+=128)sum=plus4(sum,parts[j]);
    threadgroup Quartic tmp[128];sum4(tmp,sum,lane);if(!lane)*message=tmp[0];
}
kernel void range_bind(device const char *digits,device const F *bound,device F *out,
    device const F *point,constant uint3 &p,uint i [[thread_position_in_grid]]){
    if(i>=p.x)return;
    if(!p.y){
        int a=digit_image(digits,2*i,p.z), b=digit_image(digits,2*i+1,p.z);
        out[i]=field_add(word(a),signed_scale(*point,b-a));
    }else{
        F a=bound[2*i],b=bound[2*i+1];
        out[i]=all(a==b)?a:field_add(a,times(*point,field_sub(b,a)));
    }
}

// SHA3 over a 32-byte transcript state followed by aligned public data.
inline void head_hash(thread ulong *s, uint words){
    s[words]^=6;s[16]^=1ul<<63;permutation(s);
}
kernel void head_absorb(device ulong *digest,device const uint *a,device const uint *b,
    constant uint2 &p,uint i [[thread_position_in_grid]]){
    if(i)return;
    ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];uint at=4;
    for(uint j=0;j<p.x;j++){
        s[at]^=p.y?(ulong(a[j])|(ulong(b[j])<<32)):(ulong(a[2*j])|(ulong(a[2*j+1])<<32));
        if(++at==17){permutation(s);at=0;}
    }
    head_hash(s,at);for(uint j=0;j<4;j++)digest[j]=s[j];
}
kernel void head_draw(device const ulong *digest,device F *points,constant uint &n,uint i [[thread_position_in_grid]]){
    if(i>=n)return;
    ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];s[4]=i;
    head_hash(s,5);points[i]=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
}
// Reduce both the vocabulary-wide upper bounds and the selected-token lower bounds.
kernel void head_margins(device const uchar *address,device const uint *ids,device const int *scores,
    device const F *row_eq,device const F *vocab_eq,device const F *eta,device F *partial,
    constant uint3 &p,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F acc=0;
    for(uint i=group*512+lane;i<min(p.x,(group+1)*512);i+=128){
        uint ordinal=p.y+i,element=ordinal/11,digit=ordinal%11,row=element/151937,v=element%151937;
        if(row>=p.z)break;
        long val=long(address[i])<<(digit*4);
        bool winner_bound=v==151936;
        if(!winner_bound)val=-val;
        if(!digit){
            long y=long(scores[row])-long(!winner_bound && v<ids[row]);
            val+=winner_bound?y*16384-8192+long(y<=0):y*16384+8192-long(y>=0);
        }
        F basis=times(row_eq[row],winner_bound?*eta:vocab_eq[v]);
        ulong mag=abs(val);
        F term=times(basis,F(uint(mag),uint(mag>>32),0,0));
        acc=val<0?field_sub(acc,term):field_add(acc,term);
    }
    threadgroup F tmp[128];tmp[lane]=acc;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)tmp[lane]=field_add(tmp[lane],tmp[lane+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)partial[group]=tmp[0];
}
kernel void head_weight_tiles(device const short *w,device const F *eq,device F *out,
    constant uint &vocab,uint i [[thread_position_in_grid]]){
    uint h=i%1024,start=i/1024*256;F sum=0;
    for(uint j=start;j<min(start+256,vocab);j++)sum=field_add(sum,signed_scale(eq[j],int(w[j*1024+h])));
    out[i]=sum;
}
kernel void head_factors(device const int *head,device const short *weights,device const uint *ids,
    device const F *common,device const F *row_eq,device const F *eta,device F *a,device F *b,
    constant uint &rows,uint i [[thread_position_in_grid]]){
    uint row=i/1024,h=i%1024;
    if(row>=rows){a[i]=0;b[i]=0;return;}
    a[i]=signed_scale(word(1),head[i]);
    b[i]=times(row_eq[row],field_add(common[h],signed_scale(*eta,weights[ids[row]*1024+h])));
}
kernel void head_total(device const F *partial,device F *out,constant uint &count,uint lane [[thread_index_in_threadgroup]]){
    F sum=0;for(uint j=lane;j<count;j+=128)sum=field_add(sum,partial[j]);
    threadgroup F tmp[128];tmp[lane]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)tmp[lane]=field_add(tmp[lane],tmp[lane+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)*out=tmp[0];
}

kernel void margin_seed(device const ulong *head,device const ulong *claim,device ulong *digest,
    constant uint &group,uint i [[thread_position_in_grid]]){
    if(i)return;ulong s[25]={};for(uint j=0;j<4;j++)s[j]=head[j];
    s[4]=0x76312d6e6967726dul;s[5]=group;s[6]=claim[0];s[7]=claim[1];head_hash(s,8);
    for(uint j=0;j<4;j++)digest[j]=s[j];
}
inline F signed_long(F w,long v){
    ulong m=abs(v);F x=times(w,F(uint(m),uint(m>>32),0,0));return v<0?field_sub(F(0),x):x;
}
inline F rounding_weight(device const F *w,uint n){
    if(n>=22)return w[n-18];
    uint col=n<7?0:n<14?1:n<18?2:3,shift=n<14?n%7:(n-14)%4;
    return scale_word(w[col],1u<<(4*shift));
}
inline Pair norm_digit_weight(device const NormWeights *weights,device const F *gates,uint rows,uint digit){
    if(digit>=rows*312320){
        uint at=digit-rows*312320,cell=at/28,row=cell/3072,n=at%28;
        F basis=gates[(rows+row)*3079+cell%3072],m=gates[rows*3*3079+row*4+n/7];
        return {F(0),scale_word(times(basis,m),1u<<(4*(n%7)))};
    }
    if(digit>=rows*81920){
        uint at=digit-rows*81920,i=at/25;device const F *row=gates+(i/3072)*3079;
        return {F(0),times(row[i%3072],rounding_weight(row+3072,at%25))};
    }
    device const NormWeights &w=weights[digit/80];uint j=digit%80;
    if(j>=55)return {F(0),rounding_weight(w.attention,j-55)};
    if(j>=30)return {F(0),rounding_weight(w.down,j-30)};
    if(j>=28)return {j==28?w.constantTerm:F(0),j==28?w.sign:w.complement};
    F factor=j<7?w.x:j<14?w.y:j<21?w.l:w.h;
    return {F(0),scale_word(factor,1u<<(4*(j%7)))};
}
inline F selector_weight(device const F *meta,uint at){
    uint cell=at/4;device const F *m=meta+(cell/3072)*4128;
    return times(m[16+cell%3072],m[4124+at%4]);
}
inline device const F *exp_meta(device const F *meta,uint rows,uint width,uint cell){
    return meta+rows*4128+(cell/width)*(45+2*width);
}
inline device const F *selector_coords(device const F *meta,uint ordinal,uint rows,uint width){
    uint start=rows*(151937*11+702464);
    if(ordinal>=start){uint j=ordinal-start;return exp_meta(meta,rows,width,j/4)+6+4*(j%4);}
    uint j=ordinal-rows*(151937*11+398336);return meta+(j/12288)*4128+4*(j%4);
}
inline F exp_selector_weight(device const F *meta,uint rows,uint width,uint j){
    device const F *m=exp_meta(meta,rows,width,j/4);return times(m[22+j%4],m[45+(j/4)%width]);
}
inline F gap_weight(device const F *meta,uint rows,uint width,uint j){
    uint cell=j/16;device const F *m=exp_meta(meta,rows,width,cell);
    return scale_word(times(m[26+(j%16)/8],m[45+width+cell%width]),1u<<(4*(j%8)));
}
inline Pair selector_line(device const F *m,device const F *r,uint round,uint address){
    F a=word(1),b=F(0);
    for(uint k=0;k<4;k++){
        F t=m[k],v=field_sub(word(1),t),s=field_sub(t,v);
        if(k==round){b=s;continue;}
        a=times(a,k<round?field_add(v,times(s,r[k])):(address&(1u<<k)?t:v));
    }
    return round<4?Pair{times(a,field_sub(word(1),m[round])),times(a,b)}:Pair{a,F(0)};
}
inline F qk_digit_weight(device const F *meta,uint rows,uint width,uint j){
    uint cell=j/52,d=j%52,side=d>=27,n=side?d-27:d,l=side?7:8;
    uint col=n<2*l?n/l:n<2*l+8?2+(n-2*l)/4:4+n-2*l-8;
    uint shift=n<2*l?n%l:n<2*l+8?(n-2*l)%4:0;
    device const F *m=exp_meta(meta,rows,width,cell);
    return scale_word(times(m[28+7*side+col],m[45+width+cell%width]),1u<<(4*shift));
}
// Four bounded nonnegative integers and three sign flags characterize nearest division for any positive mass.
inline F attention_digit_weight(device const F *basis,uint digit,uint rows){
    uint cell=digit/37,n=digit%37;
    if(digit>=rows*189440){uint j=digit-rows*189440;cell=rows*5120+j/25;n=j%25;n+=n>=22?12:n>=18?6:0;}
    device const F *row=basis+(cell/128)*135;
    uint col=n<7?0:n<14?1:n<24?2:n<34?3:4+n-34;
    uint shift=n<14?n%7:n<34?(n-14)%10:0;
    return times(times(row[cell%128],row[128+col]),as_type<F>(ulong2(1ul<<(4*shift),0)));
}
kernel void norm_total(device const uchar *address,device const NormWeights *weights,device F *partial,device const F *gates,device const F *meta,device const F *division,
                       constant uint3 &p,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F sum=0;uint start=p.y*151937*11;
    for(uint i=group*512+lane;i<min(47u*4096,(group+1)*512);i+=128){
        uint at=p.x+i;if(at<start||at-start>=p.y*(702464+1152*p.z))continue;
        uint gap=p.y*(702464+64*p.z);
        uint qk=gap+256*p.y*p.z;
        if(at-start>=qk){sum=field_add(sum,scale_word(qk_digit_weight(meta,p.y,p.z,at-start-qk),address[i]));continue;}
        if(at-start>=gap){sum=field_add(sum,scale_word(gap_weight(meta,p.y,p.z,at-start-gap),address[i]));continue;}
        if(at-start>=p.y*702464){
            uint j=at-start-p.y*702464;device const F *m=selector_coords(meta,at,p.y,p.z);F v=word(1);
            for(uint b=0;b<4;b++)v=times(v,address[i]&(1u<<b)?m[b]:field_sub(word(1),m[b]));
            sum=field_add(sum,times(v,exp_selector_weight(meta,p.y,p.z,j)));continue;
        }
        if(at-start>=p.y*410624){sum=field_add(sum,scale_word(attention_digit_weight(division,at-start-p.y*410624,p.y),address[i]));continue;}
        if(at-start>=p.y*398336){
            uint n=at-start-p.y*398336;device const F *m=meta+(n/(4*3072))*4128+4*(n%4);
            F val=word(1);for(uint b=0;b<4;b++)val=times(val,(address[i]&(1u<<b))?m[b]:field_sub(word(1),m[b]));
            sum=field_add(sum,times(val,selector_weight(meta,n)));continue;
        }
        Pair w=norm_digit_weight(weights,gates,p.y,at-start);sum=field_add(sum,field_add(w.zero,scale_word(w.quadratic,address[i])));
    }
    threadgroup F tmp[128];tmp[lane]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)tmp[lane]=field_add(tmp[lane],tmp[lane+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)partial[group]=field_add(partial[group],tmp[0]);
}
// Per physical digit, L = constant + slope*address; B weights the Boolean check.
kernel void margin_weights(device const uint *ids,device const int *scores,device const F *token_eq,
    device const F *vocab_eq,device const F *eta,device const F *anchors,device const F *address_row_eq,
    device Quartic *weights,device const NormWeights *norm,device const F *gates,device const F *meta,device const F *division,constant uint3 &p,uint i [[thread_position_in_grid]]){
    if(i>=47*4096)return;
    uint ordinal=p.x+i,element=ordinal/11,digit=ordinal%11,row=element/151937,v=element%151937;
    F c=0,w=0;
    if(row<p.y){
        bool lower=v==151936;
        F basis=times(token_eq[row],lower?*eta:vocab_eq[v]);
        long y=long(scores[row])-long(!lower&&v<ids[row]);
        if(!digit)c=signed_long(basis,lower?y*16384-8192+long(y<=0):y*16384+8192-long(y>=0));
        w=signed_long(basis,(lower?1l:-1l)*(1l<<(4*digit)));
    }
    F sel=0;uint first=p.y*(151937*11+398336);
    if(ordinal>=first && ordinal-first<p.y*12288)sel=selector_weight(meta,ordinal-first);
    if(row>=p.y && ordinal-p.y*151937*11<p.y*398336){Pair q=norm_digit_weight(norm,gates,p.y,ordinal-p.y*151937*11);c=q.zero;w=q.quadratic;}
    uint tail=p.y*(151937*11+410624);if(ordinal>=tail && ordinal-tail<p.y*291840)w=attention_digit_weight(division,ordinal-tail,p.y);
    uint key_start=p.y*(151937*11+702464);
    if(ordinal>=key_start && ordinal-key_start<64*p.y*p.z)sel=exp_selector_weight(meta,p.y,p.z,ordinal-key_start);
    uint gap=key_start+64*p.y*p.z;if(ordinal>=gap && ordinal-gap<256*p.y*p.z)w=gap_weight(meta,p.y,p.z,ordinal-gap);
    uint qk=gap+256*p.y*p.z;if(ordinal>=qk && ordinal-qk<832*p.y*p.z)w=qk_digit_weight(meta,p.y,p.z,ordinal-qk);
    F eq=address_row_eq[i%4096];uint poly=i/4096;
    weights[i]={field_add(c,times(eq,anchors[16+poly])),w,times(eq,anchors[63+poly]),sel};
}
inline F bit_eq(F x,F y){return field_add(times(x,y),times(field_sub(word(1),x),field_sub(word(1),y)));}
struct DigitPair {F o,od,v,vd,addr;};
// All active positions sharing a nibble use the same five factors in each address round.
kernel void margin_nibbles(device const F *r,device const F *anchor,device DigitPair *lut,
    constant uint &mode,uint a [[thread_position_in_grid]]){
    if(a>=16)return;
    uint j=mode&7;
    F one=word(1),o=one,v=one,value=0;
    for(uint bit=0;bit<4;bit++){
        bool set=(a>>bit)&1; F t=anchor[bit];uint place=((mode&16)&&bit<1)||((mode&8)&&bit<2)?0:1u<<bit;
        if(bit<j){o=times(o,set?r[bit]:field_sub(one,r[bit]));v=times(v,bit_eq(r[bit],t));value=field_add(value,scale_word(r[bit],place));}
        if(bit>j){v=times(v,set?t:field_sub(one,t));if(set)value=field_add(value,word(place));}
    }
    if(j==4){lut[a]={o,F(0),v,F(0),value};return;}
    F t=anchor[j];bool set=(a>>j)&1;
    lut[a]={set?F(0):o,set?o:field_sub(F(0),o),times(v,field_sub(one,t)),times(v,field_sub(field_add(t,t),one)),value};
}
inline Quartic margin_coeff(F a,F b,F u,F du,F v,F dv){
    F one=word(1),b2=times(b,b);
    return {times(a,field_add(u,times(v,field_sub(a,one)))),
            field_add(times(b,du),field_add(times(v,b2),times(dv,times(b,field_sub(field_add(a,a),one))))),
            times(dv,b2),F(0)};
}
kernel void margin_address_round(device const uchar *address,device const Quartic *weight,
    device const DigitPair *lut,device Quartic *out,device const F *meta,device const F *r,constant uint4 &cfg,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint j=cfg.x;Quartic sum={};
    for(uint i=group*512+lane;i<(group+1)*512;i+=128){
        uint a=address[i];if(a==16)continue;
        DigitPair l=lut[a];Quartic w=weight[i];
        F u=field_add(w.a,times(w.b,l.addr)),du=scale_word(w.b,!cfg.z&&((cfg.w==0&&j<2)||(cfg.w==2&&j<1))?0:1u<<j);
        if(any(w.d!=F(0))){Pair q=selector_line(cfg.z?selector_coords(meta,cfg.y+i,cfg.z,cfg.w):meta,r,j,a);
            u=field_add(u,times(w.d,q.zero));du=field_add(du,times(w.d,q.quadratic));}
        sum=plus4(sum,margin_coeff(l.o,l.od,u,du,times(w.c,l.v),times(w.c,l.vd)));
    }
    threadgroup Quartic tmp[128];sum4(tmp,sum,lane);if(!lane)out[group]=tmp[0];
}
kernel void margin_rows(device const uchar *addr,device const Quartic *weight,device const DigitPair *lut,
    device Quartic *out,device const F *meta,device const F *r,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint a=addr[i];DigitPair l=lut[a&15];Quartic w=weight[i];
    F u=field_add(w.a,times(w.b,l.addr));
    if(any(w.d!=F(0))){Pair q=selector_line(cfg.y?selector_coords(meta,cfg.x+i,cfg.y,cfg.z):meta,r,4,0);u=field_add(u,times(w.d,q.zero));}
    out[i]={a==16?F(0):l.o,u,times(w.c,l.v),F(0)};
}
kernel void margin_row_round(device const Quartic *src,device Quartic *out,constant uint &pairs,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    Quartic sum={};
    for(uint i=group*512+lane;i<min(pairs,(group+1)*512);i+=128){
        Quartic x=src[2*i],y=src[2*i+1];
        sum=plus4(sum,margin_coeff(x.a,field_sub(y.a,x.a),x.b,field_sub(y.b,x.b),x.c,field_sub(y.c,x.c)));
    }
    threadgroup Quartic tmp[128];sum4(tmp,sum,lane);if(!lane)out[group]=tmp[0];
}
kernel void margin_row_bind(device const Quartic *src,device Quartic *out,device const F *r,
    constant uint &pairs,uint i [[thread_position_in_grid]]){
    if(i>=pairs)return;Quartic x=src[2*i],y=src[2*i+1];
    out[i]={fold(x.a,y.a,*r),fold(x.b,y.b,*r),fold(x.c,y.c,*r),F(0)};
}
inline void bind_cubic(device F *messages,device ulong *digest,device F *r,Quartic sum){
    messages[0]=sum.a;messages[1]=sum.b;messages[2]=sum.c;
    ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];
    for(uint j=0;j<3;j++){ulong2 f=as_type<ulong2>(messages[j]);s[4+2*j]=f.x;s[5+2*j]=f.y;}
    head_hash(s,10);for(uint j=0;j<4;j++)digest[j]=s[j];*r=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
}
kernel void margin_round_end(device const Quartic *parts,device F *messages,device ulong *digest,
    device F *r,constant uint &groups,uint lane [[thread_index_in_threadgroup]]){
    Quartic sum={};for(uint i=lane;i<groups;i+=128)sum=plus4(sum,parts[i]);
    threadgroup Quartic tmp[128];sum4(tmp,sum,lane);if(lane)return;
    bind_cubic(messages,digest,r,tmp[0]);
}
kernel void margin_terminal(device const Quartic *rows,device F *evals,constant uint &unused,uint i [[thread_position_in_grid]]){
    if(i<47)evals[i]=rows[i].a;
}

kernel void opening_basis(device const F *point,device F *basis,constant uint4 &p,uint i [[thread_position_in_grid]]){
    if(i>=p.x)return;F v=word(1);
    for(uint bit=0;(1u<<bit)<p.x;bit++){
        uint j=p.w?p.y+bit:(bit<p.y?bit:bit+p.z);
        v=times(v,((i>>bit)&1)?point[j]:field_sub(word(1),point[j]));
    }
    basis[i]=v;
}

kernel void relation_start(device const F *ch,device const F *mix,device const F *root,
    device const F *evaluation,device const F *values,device const F *weights,
    device const F *image,device F *result,constant uint4 &cfg,uint lane [[thread_index_in_threadgroup]]){
    if(lane)return;
    F a={},b={},scalar={};
    for(int i=15;i>=0;i--){
        a=field_add(times(a,ch[0]),root[i]);
        b=field_add(times(b,ch[0]),evaluation[i]);
    }
    for(uint i=0;i<cfg.y;i++) scalar=field_add(scalar,times(values[i],weights[i]));
    F joint=times(*image,*mix), terms[3]={a,b,scalar};
    for(uint j=0;j<3;j++){
        F t=terms[j];
        for(uint k=0;k<4;k++){
            F x=ch[1+cfg.x+k];
            t=times(t,((cfg.z-2+j)>>k)&1?x:field_sub(word(1),x));
        }
        joint=field_add(joint,t);
    }
    *result=joint;
}

// First relation round: contract w(w+1) with the equality weights of all higher bits.
// Binary compression spans use the independent binary-test challenge as well.
kernel void relation_digit_terms(device const char *w,device const uint *spans,device const F *basis,
    device const F *mix,device Quartic *parts,constant uint4 &p,uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]){
    Quartic acc={};
    for(uint i=group*512+lane;i<min((group+1)*512,p.x/2);i+=128){
        int a=w[2*i], delta=int(w[2*i+1])-a;
        if(!delta && (a==0||a==-1))continue;
        uint lo=0,hi=p.y;
        while(lo+1<hi){uint m=(lo+hi)/2;if(spans[6*m+5]<=2*i)lo=m;else hi=m;}
        F weight=times(basis[i%p.z],basis[p.z+i/p.z]);
        weight=times(weight,spans[6*lo+1]>=7?field_add(mix[0],mix[1]):mix[1]);
        acc.a=field_add(acc.a,signed_scale(weight,a*(a+1)));
        acc.b=field_add(acc.b,signed_scale(weight,delta*(2*a+1)));
        acc.c=field_add(acc.c,scale_word(weight,delta*delta));
    }
    threadgroup Quartic scratch[128];sum4(scratch,acc,lane);if(!lane)parts[group]=scratch[0];
}
kernel void relation_digit_round(device Quartic *out,device const F *r,constant uint &unused,
    uint i [[thread_position_in_grid]]){
    if(i)return;
    Quartic q=*out;F a=field_sub(word(1),r[0]),b=field_sub(r[0],a);
    *out={times(a,q.a),field_add(times(a,q.b),times(b,q.a)),
          field_add(times(a,q.c),times(b,q.b)),times(b,q.c)};
}

inline F fpow(F x,uint n){
    F v=word(1);while(n){if(n&1)v=times(v,x);n>>=1;if(n)x=times(x,x);}return v;
}
// Scalars shared by every coefficient of the row-weighted relation matrix.
kernel void relation_scalars(device const F *challenge,device F *t,constant uint &cfg,uint i [[thread_position_in_grid]]){
    uint rounds=cfg&255,base=cfg>>8;
    if(i<=512)t[i]=fpow(challenge[0],i);
    else if(i<529){
        F v=word(1);for(uint j=0;j<4;j++){F x=challenge[1+rounds+j];v=times(v,((i-513)>>j)&1?x:field_sub(word(1),x));}t[i]=v;
    }else if(i<572)t[i]=fpow(word(base?1u<<base:8),i-529);
}
kernel void relation_key(device const F *key,device const F *t,device F *out,constant uint2 &p,uint i [[thread_position_in_grid]]){
    if(i>=p.y)return;F sum={};for(uint j=0;j<p.x;j++)sum=field_add(sum,times(t[j],key[i*p.x+j]));out[i]=sum;
}
kernel void relation_coins(device const short *coins,device const F *t,device F *out,constant uint2 &p,uint i [[thread_position_in_grid]]){
    if(i>=p.x)return;F sum={};for(uint j=0;j<p.y;j++){short n=coins[i*p.y+j];F v=t[abs(n)-1];sum=n<0?field_sub(sum,v):field_add(sum,v);}out[i]=sum;
}
inline uint key_offset(uint d){return d==128?0:d==32?8192:d==16?10240:10496;}
struct RelationLayout {Layout root;uint spans;};
kernel void relation_linear(device const uint *spans,device const F *t,device const F *keys,
    device const F *coin,device const F *gamma,device const F *col_eq,device const F *block_eq,
    device F *out,constant RelationLayout &shape,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    const Layout l=shape.root;
    // Groups cover 128 consecutive physical witness coefficients. Every span starts on a 16-coefficient boundary.
    uint j=128*group+lane,lo=0,hi=shape.spans,polys=l.polys;
    while(lo+1<hi){uint m=(lo+hi)/2;if(spans[6*m+5]<=j)lo=m;else hi=m;}
    device const uint *s=spans+6*lo;uint kind=s[1],n=s[3],ring=s[4],i=j-s[5];
    uint d=l.degree,c=l.cols,b=l.blocks,r=l.ranks,ns=l.slices,depth=d==512?2:3;
    device const F *beta=t+513,*gadget=t+529;
    uint br=1+r,er=br+ns,fr=er+1,last=fr+4;
    F v={};
    if(kind==1){
        uint k=i%d,h=i/d%depth,pos=i/d/depth%c;F ax={};
        for(uint a=0;a<r;a++)ax=field_add(ax,times(beta[1+a],keys[key_offset(d)+a*c+pos]));
        v=field_sub(F(0),times(times(gadget[h],t[k]),field_add(ax,times(beta[0],col_eq[pos]))));
    }else if(kind==2||kind==3){
        bool image=kind==3;uint per=image?b/ns:b,nr=image?r:1;
        uint src=s[2]+i/(43*128)*128+i%128,physical=src/(nr*d),poly=(physical/per)%polys;
        uint slice=physical/(per*polys),block=slice*per+physical%per,row=src/d%nr,h=i/128%43,k=src%d;
        uint slot=((physical%(per*polys)*nr+row)*(d/128)+k/128)*43+h;
        v=times(times(beta[image?br+slice:er],keys[slot]),t[k%128]);
        F rest=times(times(coin[poly*b+block],beta[image?1+row:0]),t[k]);
        if(!image)rest=field_add(rest,times(times(beta[last],gamma[poly]),block_eq[block*d+k]));
        v=field_add(v,times(gadget[h],rest));
    }else if(kind>=4 && kind<=6){
        uint h=i/ring%43,k=i%ring,row=0;
        if(kind==4)row=i/(43*ring);
        else if(ring==128)row=kind==5?br+i/(43*ring):er;
        else row=fr+(ring==16?2:0)+(kind==6);
        v=field_sub(F(0),times(times(beta[row],gadget[h]),times(field_add(word(1),t[ring]),t[k])));
    }else if(kind>=7 && i<128*n){
        bool root=kind==7;uint slices=root?ns:1;
        bool first=s[2]==16+slices*128+48;
        uint prev=first?128:32,next=first?32:16,k=i%n,h=i/n;
        uint from=first?(root?br+k/128:er):fr+!root,to=fr+(!first)*2+!root;
        F power=F(0);power[h/32]=1u<<(h%32);
        F projected=times(beta[to],times(keys[key_offset(next)+i/next],t[i%next]));
        v=field_sub(projected,times(times(beta[from],power),t[k%prev]));
    }
    out[j]=v;
}
kernel void relation_linear_terms(device const char *w,device const F *l,device Quartic *out,constant uint &n,
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    Quartic acc={};for(uint i=512*g+lane;i<min(n/2,512*(g+1));i+=128){
        int a=w[2*i],b=int(w[2*i+1])-a;F u=l[2*i],v=field_sub(l[2*i+1],u);
        acc.a=field_add(acc.a,signed_scale(u,a));
        acc.b=field_add(acc.b,field_add(signed_scale(u,b),signed_scale(v,a)));
        acc.c=field_add(acc.c,signed_scale(v,b));
    }
    threadgroup Quartic sh[128];sum4(sh,acc,lane);if(!lane)out[g]=sh[0];
}

kernel void relation_first_message(device const Quartic *digit,device const Quartic *linear,device Quartic *out,
    constant uint &unused,uint i [[thread_position_in_grid]]){
    if(i)return; Quartic v=plus4(*digit,*linear);*out={v.a,v.c,v.d,F(0)};
}
kernel void relation_first_bind(device const char *w,device const F *linear,device const uint *spans,
    device const F *basis,device const F *anchors,device const F *r,device Quartic *out,
    constant uint4 &p,uint i [[thread_position_in_grid]]){
    uint half_domain=1u<<(p.w-1);if(i>=half_domain)return;
    uint lo=0,hi=p.y;while(lo+1<hi){uint m=(hi+lo)/2;if(spans[m*6+5]<=2*i)lo=m;else hi=m;}
    F mix=anchors[p.w+1];
    if(2*i<p.x&&spans[6*lo+1]>=7)mix=field_add(mix,anchors[p.w]);
    F q=times(mix,times(basis[i%p.z],basis[p.z+i/p.z]));
    q=times(q,fold(field_sub(word(1),anchors[0]),anchors[0],*r));
    F v={},l={};
    if(2*i<p.x){
        int a=w[2*i];v=field_add(signed_scale(word(1),a),signed_scale(*r,int(w[2*i+1])-a));
        l=fold(linear[2*i],linear[2*i+1],*r);
    }
    out[i]={v,field_add(l,field_add(q,q)),q,F(0)};
}

// Contract the column coordinate of the successor witness. For degree 128 the
// lowest coordinate selects between two coefficients of each degree-64 ring.
kernel void successor_evaluation(device const char *digits,device const F *columns,
    device const F *point,device F *evaluations,constant uint4 &shape,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint block=group/64,k=group%64,d=shape.x,cols=shape.y,stride=d/64;
    Pair sums={};
    for(uint col=lane;col<cols;col+=128){
        uint j=(block*cols+col)*d+k*stride;
        if(j>=shape.z)break;
        sums.zero=field_add(sums.zero,signed_scale(columns[col],digits[j]));
        if(stride==2)sums.quadratic=field_add(sums.quadratic,signed_scale(columns[col],digits[j+1]));
    }
    threadgroup Pair tmp[128];tmp[lane]=sums;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)tmp[lane]=combine(tmp[lane],tmp[lane+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)evaluations[group]=stride==1?tmp[0].zero:fold(tmp[0].zero,tmp[0].quadratic,*point);
}

// Batch sum(x²) and sum(eq * weight * x) into one residual-row evaluation.
kernel void rms_square(device const int *residual,device const uint *positions,device const ulong *head,
    device F *records,device const int *normalized,device const F *eq,device const int *weights,device F *scratch,constant uint &unused,uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup F x[1024],point; device F *right=scratch+row*1024;
    threadgroup Pair sh[128];device F *out=records+35*row;
    ulong total=as_type<ulong2>(out[0]).x,d=out[34].x;
    Pair projected={};
    for(uint k=lane;k<1024;k+=128){
        x[k]=signed_scale(word(1),residual[positions[row]*1024+k]);
        int y=normalized[row*1024+k];
        long rem=long(residual[positions[row]*1024+k])*weights[k]-long(d)*y;
        projected=combine(projected,{signed_scale(eq[k],y),signed_scale(eq[k],int(rem))});
    }
    reduce(sh,projected,lane);
    ulong digest[4]={};
    if(!lane){
        ulong s[25]={};for(uint j=0;j<4;j++)s[j]=head[j];
        s[4]=0x31762d736d722d71ul;s[5]=row;s[6]=positions[row];s[7]=total;out[22]=sh[0].zero;out[23]=sh[0].quadratic;
        for(uint j=0;j<2;j++){s[8+j]=as_type<ulong2>(out[22])[j];s[10+j]=as_type<ulong2>(out[23])[j];}
        head_hash(s,12);point=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
        for(uint j=0;j<4;j++)digest[j]=s[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=lane;k<1024;k+=128)right[k]=field_add(x[k],times(point,signed_scale(eq[k],weights[k])));
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(uint h=512,r=0;h;h>>=1,r++){
        Pair v={};for(uint j=lane;j<h;j+=128){v=combine(v,product(x[j],right[j],x[j+h],right[j+h]));}
        reduce(sh,v,lane);
        if(!lane){
            ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];
            Pair m=sh[0];out[1+2*r]=m.zero;out[2+2*r]=m.quadratic;
            for(uint j=0;j<2;j++){s[4+j]=as_type<ulong2>(m.zero)[j];s[6+j]=as_type<ulong2>(m.quadratic)[j];}
            head_hash(s,8);for(uint j=0;j<4;j++)digest[j]=s[j];out[24+r]=point=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=lane;j<h;j+=128){x[j]=fold(x[j],x[h+j],point);right[j]=fold(right[j],right[h+j],point);}
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
    if(!lane)out[21]=x[0];
}
kernel void norm_seal(device const ulong *head,device const ulong *records,device ulong *sealed,
                      constant uint3 &layout,uint i [[thread_position_in_grid]]){
    if(i)return;
    ulong s[25]={};for(uint j=0;j<4;j++)s[j]=head[j];uint at=4;
    for(uint row=0;row<layout.x;row++)for(uint j=0;j<layout.z;j++){
        s[at]^=records[row*layout.y+j];if(++at==17){permutation(s);at=0;}
    }
    head_hash(s,at);for(uint j=0;j<4;j++)sealed[j]=s[j];
}
kernel void norm_coefficients(device const F *records,device const F *blocks,device const ulong *sealed,device const F *eq,
                              device const int *weights,device NormWeights *coefficients,device F *gates,device F *meta,constant uint &rows,
                              uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup F mix[38];device const F *coords=records+35*row+24;uint d=coords[10].x;
    if(lane<38){ulong s[25]={};for(uint j=0;j<4;j++)s[j]=sealed[j];s[4]=row*38+lane;
        head_hash(s,5);mix[lane]=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<4){gates[rows*3*3079+row*4+lane]=mix[25+lane];meta[row*4128+4124+lane]=mix[29+lane];}
    if(lane<3){
        uint base=10+5*lane;F q=mix[base],span=mix[base+1],rem=mix[base+2],gap=mix[base+3],flag=mix[base+4];
        F tag=field_sub(field_sub(flag,gap),scale_word(span,0xffffffe));
        F w[7]={field_add(q,span),span,field_add(rem,gap),gap,field_sub(field_add(tag,q),rem),field_sub(tag,scale_word(q,0xfffffff)),flag};
        for(uint j=0;j<7;j++)gates[(lane*rows+row)*3079+3072+j]=w[j];
    }
    for(uint j=lane;j<1024;j+=128){
        F basis=word(1);for(uint k=0;k<10;k++)basis=times(basis,(j&(512>>k))?coords[k]:field_sub(word(1),coords[k]));
        F a=times(basis,mix[0]),b=times(eq[j],mix[1]),c=times(eq[j],mix[2]),h=times(eq[j],mix[3]),t=times(eq[j],mix[4]);
        F shift=field_sub((d%2==0)?c:F(0),scale_word(b,0xfffffff)),constantTerm=field_sub(F(0),scale_word(c,uint(d/2)));
        if(weights[j]<0){constantTerm=field_add(constantTerm,shift);shift=field_sub(F(0),shift);}
        NormWeights w={a,b,field_add(c,h),h,constantTerm,field_add(field_sub(t,scale_word(a,0xfffffff)),shift),t};
        for(uint op=0;op<2;op++){
            if(op){device const F *r=blocks+247*row+235;basis=word(1);for(uint k=0;k<10;k++)basis=times(basis,j&(512>>k)?r[k]:field_sub(word(1),r[k]));}
            uint off=op?33:5;F q=times(basis,mix[off]),span=times(basis,mix[off+1]),rem=times(basis,mix[off+2]),gap=times(basis,mix[off+3]),flag=times(basis,mix[off+4]);
            F tag=field_sub(field_sub(flag,gap),scale_word(span,0xffffffe));
            F coef[7]={field_add(q,span),span,field_add(rem,gap),gap,field_sub(field_add(tag,q),rem),field_sub(tag,scale_word(q,0xfffffff)),flag};
            for(uint z=0;z<7;z++)if(op)w.attention[z]=coef[z];else w.down[z]=coef[z];
        }
        coefficients[row*1024+j]=w;
    }
}

// Split the residual addition at the point returned by the final normalization.
kernel void down_start(device const F *eq,device const int *mid,device const int *rem,
                       device const ulong *sealed,device ulong *chain,device F *out,
                       constant uint4 &cfg,uint lane [[thread_index_in_threadgroup]]){
    threadgroup Pair tmp[128];Pair v={};
    for(uint i=lane;i<1024;i+=128){uint j=cfg.y*1024+i;
        v=combine(v,{signed_scale(eq[i],mid[j]),signed_scale(eq[i],rem[j])});}
    reduce(tmp,v,lane);
    if(!lane){
        device F *values=out+cfg.z;values[0]=tmp[0].zero;values[1]=tmp[0].quadratic;
        ulong s[25]={};for(uint i=0;i<4;i++)s[i]=sealed[i];
        s[4]=cfg.z?0x31762d6a72706ful:0x31762d6e776f64ul;s[5]=cfg.x;
        for(uint i=0;i<4;i++)s[6+i]=((device ulong*)values)[i];
        if(cfg.z){s[10]=as_type<ulong2>(out[234]).x;s[11]=as_type<ulong2>(out[234]).y;}
        head_hash(s,cfg.z?12:10);for(uint i=0;i<4;i++)chain[i]=s[i];
    }
}
kernel void down_factors(device const int *gate,device F *a,device F *b,
                         constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    a[i]=i<cfg.y?signed_scale(word(1),gate[cfg.x*cfg.y+i]):F(0);
    if(i>=cfg.y)b[i]=F(0);
}
kernel void down_end(device const F *messages,device const F *gate,device F *out,
                     constant uint &rounds,uint i [[thread_position_in_grid]]){
    if(i<2*rounds)out[2+i]=messages[i];if(i==2*rounds)out[2+i]=gate[0];
}

// Two distances encode an integer quotient in its strictly positive, strictly
// negative, or zero interval. The other two enforce the corresponding tie rule.
inline void rounding_digits(int q,int r,device uchar *out){
    int p=q>0,n=q<0;
    uint4 v=uint4(q-p+0xfffffff*n,0xfffffff*p-n-q,r+8191+p,8191-r+n);
    for(uint k=0;k<22;k++){
        uint col=k<7?0:k<14?1:k<18?2:3,shift=k<14?k%7:(k-14)%4;out[k]=(v[col]>>(4*shift))&15;
    }
    out[22]=p;out[23]=n;out[24]=1-p-n;
}

kernel void down_digits(device const int *residual,device const int *skip,device const int *rem,
                        device const uint *pos,device uchar *digits,constant uint &offset,uint i [[thread_position_in_grid]]){
    uint j=pos[i/1024]*1024+i%1024;rounding_digits(residual[j]-skip[j],rem[j],digits+i*80+offset);
}
kernel void gate_digits(device const int *gate,device const int *up,device const int *rounded,device const int *lut,
                        device const uint *pos,device uchar *digits,constant uint &unused,uint i [[thread_position_in_grid]]){
    uint j=pos[i/3072]*3072+i%3072;int g=silu_value(gate[j],lut);
    rounding_digits(rounded[j],int(long(g)*up[j]-long(rounded[j])*16384),digits+i*25);
}
// Fold all three factors of eq(point,j) * SiLU(g[j]) * up[j] on the GPU.
kernel void gated_sum(device const int *gate,device const int *up,device const int *rounded,
                      device const int *lut,device F *eq,device F *a,device F *b,device const ulong *chain,
                      device F *out,device F *basis,device F *coords,device ulong *next,constant uint &row,uint lane [[thread_index_in_threadgroup]]){
    threadgroup Quartic tmp[128];threadgroup F point;F rem=0;
    for(uint j=lane;j<4096;j+=128){
        int g=0,u=0;
        if(j<3072){
            basis[j]=eq[j];uint i=row*3072+j;g=silu_value(gate[i],lut);u=up[i];
            rem=field_add(rem,signed_long(eq[j],long(g)*u-long(rounded[i])*16384));
        }
        a[j]=signed_scale(word(1),g);b[j]=signed_scale(word(1),u);
    }
    sum4(tmp,{rem,F(0),F(0),F(0)},lane);ulong digest[4]={};
    if(!lane){
        out[27]=tmp[0].a;ulong s[25]={};for(uint k=0;k<4;k++)s[k]=chain[k];
        s[4]=0x31762d65746167ul;
        for(uint k=0;k<4;k++)s[5+k]=((device ulong*)(out+26))[k];
        head_hash(s,9);for(uint k=0;k<4;k++)digest[k]=s[k];
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(uint h=2048,r=0;h;h>>=1,r++){
        Quartic sum={};
        for(uint i=lane;i<h;i+=128){
            F e=eq[i],de=field_sub(eq[i+h],e),x=a[i],dx=field_sub(a[i+h],x),y=b[i],dy=field_sub(b[i+h],y);
            F xy=times(dx,dy);
            sum=plus4(sum,{times(e,times(x,y)),field_add(times(e,xy),times(de,field_add(times(dx,y),times(x,dy)))),times(de,xy),F(0)});
        }
        sum4(tmp,sum,lane);
        if(!lane){
            ulong s[25]={};for(uint k=0;k<4;k++)s[k]=digest[k];
            device F *m=out+28+3*r;m[0]=tmp[0].a;m[1]=tmp[0].b;m[2]=tmp[0].c;
            for(uint k=0;k<6;k++)s[k+4]=((device ulong*)m)[k];
            head_hash(s,10);for(uint k=0;k<4;k++)digest[k]=s[k];coords[r]=point=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<h;i+=128){eq[i]=fold(eq[i],eq[i+h],point);a[i]=fold(a[i],a[i+h],point);b[i]=fold(b[i],b[i+h],point);}
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
    if(!lane){out[64]=a[0];out[65]=b[0];for(uint k=0;k<4;k++)next[k]=digest[k];}
}

inline int4 silu_interval(uint key,device const int *lut){
    if(key==8194)return int4(262176,262176,0,0xfffffff-262176);
    if(key>=8193)return int4(-0xfffffff,0,0xfffffff-262176,0);
    int t=int(key)-4096,lo=t*64-32+int(t<=0),hi=t*64+32-int(t>=0);
    return int4(lo,lut?lut[key]:0,hi-lo,0);
}
inline uint silu_key(int x){
    int t=int(nearest(x,64));return t < -4096 ? 8193 : t>4096 ? 8194 : uint(t+4096);
}
inline uint4 silu_slacks(int x,uint key,int4 interval){
    int step=x-interval.x,u0=key==8194?0:step,u1=step-u0;
    return uint4(u0,interval.z-u0,u1,interval.w-u1);
}
kernel void up_digits(device const int *up,device const short2 *rem,device const uint *pos,device uchar *out,
                      device const int *gate,device const int *lut,constant uint &count,uint i [[thread_position_in_grid]]){
    uint j=pos[i/3072]*3072+i%3072;
    rounding_digits(up[j],rem[j].y,out+i*25);
    rounding_digits(gate[j],rem[j].x,out+(count*3072+i)*25);
    uint key=silu_key(gate[j]);uint4 slack=silu_slacks(gate[j],key,silu_interval(key,lut));
    device uchar *digits=out+count*3072*50+i*28;
    for(uint n=0;n<28;n++)digits[n]=(slack[n/7]>>(4*(n%7)))&15;
    for(uint n=0;n<4;n++)out[count*3072*78+i*4+n]=(key>>(4*n))&15;
}
kernel void up_start(device const F *eq,device const short2 *rem,device const int *hidden,device F *a,
                     device ulong *chain,device F *out,device F *basis,device const int *gate,
                     constant uint2 &shape,uint lane [[thread_index_in_threadgroup]]){
    threadgroup Quartic tmp[128];Quartic sum={};
    for(uint j=lane;j<3072;j+=128){
        uint i=shape.x*3072+j;F e=eq[j];basis[j]=basis[shape.y*3079+j]=e;
        sum=plus4(sum,{signed_scale(e,rem[i].y),signed_scale(e,gate[i]),signed_scale(e,rem[i].x),F(0)});
    }
    for(uint j=lane;j<1024;j+=128)a[j]=signed_scale(word(1),hidden[shape.x*1024+j]);
    sum4(tmp,sum,lane);
    if(!lane){
        out[66]=tmp[0].a;out[67]=tmp[0].b;out[68]=tmp[0].c;
        ulong s[25]={};for(uint j=0;j<4;j++)s[j]=chain[j];
        s[4]=0x32762d7075ul;for(uint j=0;j<10;j++)s[5+j]=((device ulong*)(out+64))[j];
        head_hash(s,15);for(uint j=0;j<4;j++)chain[j]=s[j];
    }
}
kernel void up_end(device const F *m,device const F *a,device F *out,constant uint &unused,uint i [[thread_position_in_grid]]){
    if(i<20)out[69+i]=m[i];if(i==20)out[89]=a[0];
}
kernel void projection_pair(device const F *up,device const F *gate,device const F *seed,device F *out,
                            constant uint2 &shape,uint i [[thread_position_in_grid]]){
    F a=0,b=0;for(uint t=0;t<shape.x;t++){uint j=t*shape.y+i;a=field_add(a,up[j]);b=field_add(b,gate[j]);}
    out[i]=field_add(a,times(field_add(seed[0],F(0)),b));
}

// For each SiLU interval, x=low+u0+u1 and y=base+u1.
// Interior and lower-tail intervals use u0; the identity tail uses u1.
kernel void silu_clear(device atomic_uint *bins,constant uint &unused,uint i [[thread_position_in_grid]]){
    atomic_store_explicit(bins+i,~0u,memory_order_relaxed);
}
kernel void silu_scatter(device const int *gate,device const int *lut,device const F *eq,
                         device atomic_uint *bins,device uint *links,device F *out,device ulong *chain,
                         constant uint &row,uint lane [[thread_index_in_threadgroup]]){
    Quartic sum={};threadgroup Quartic tmp[128];
    for(uint j=lane;j<3072;j+=128){
        int x=gate[row*3072+j];uint key=silu_key(x);
        links[j]=atomic_exchange_explicit(bins+key,j,memory_order_relaxed);
        uint4 v=silu_slacks(x,key,silu_interval(key,lut));
        sum=plus4(sum,{scale_word(eq[j],v.x),scale_word(eq[j],v.y),scale_word(eq[j],v.z),scale_word(eq[j],v.w)});
    }
    sum4(tmp,sum,lane);
    if(!lane){
        out[90]=tmp[0].a;out[91]=tmp[0].b;out[92]=tmp[0].c;out[93]=tmp[0].d;
        ulong s[25]={};for(uint j=0;j<4;j++)s[j]=chain[j];s[4]=0x31762d756c6973ul;
        for(uint j=0;j<10;j++)s[5+j]=((device ulong*)(out+89))[j];
        head_hash(s,15);for(uint j=0;j<4;j++)chain[j]=s[j];
    }
}
kernel void silu_table(device const uint *bins,device const uint *links,device const F *eq,device const F *mix,
                       device const int *lut,device F *a,device F *b,constant uint &unused,uint key [[thread_position_in_grid]]){
    F h=0;for(uint j=bins[key];j!=~0u;j=links[j])h=field_add(h,eq[j]);
    int4 v=silu_interval(key,lut);F y=0;for(uint k=0;k<4;k++)y=field_add(y,signed_scale(mix[k],v[k]));
    a[key]=h;b[key]=y;
}
kernel void silu_end(device const F *m,device const F *a,device F *out,constant uint &unused,uint i [[thread_position_in_grid]]){
    if(i<28)out[94+i]=m[i];if(i==28)out[122]=a[0];
}

// Expand only the four selected nibbles at the random table point. All 12
// row rounds reuse this buffer; no 3072-by-16384 selector matrix is built.
kernel void silu_select(device const int *gate,device const F *eq,device const F *point,device F *scratch,
                        device F *meta,device ulong *chain,device const F *out,constant uint &row,
                        uint lane [[thread_index_in_threadgroup]]){
    threadgroup F lut[64];
    if(lane<16)meta[lane]=lane<14?point[13-lane]:F(0);
    if(lane<64){
        F e=word(1);
        for(uint k=0;k<4;k++){
            uint b=(lane/16)*4+k;F t=b<14?point[13-b]:F(0);
            e=times(e,((lane>>k)&1)?t:field_sub(word(1),t));
        }
        lut[lane]=e;
    }
    if(!lane){ulong s[25]={};for(uint k=0;k<4;k++)s[k]=chain[k];
        ulong2 v=as_type<ulong2>(out[122]);s[4]=v.x;s[5]=v.y;head_hash(s,6);for(uint k=0;k<4;k++)chain[k]=s[k];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<4096;j+=128){
        uint key=j<3072?silu_key(gate[row*3072+j]):0;scratch[j]=eq[j];
        for(uint n=0;n<4;n++)scratch[(n+1)*4096+j]=j<3072?lut[16*n+((key>>(4*n))&15)]:F(0);
    }
}
inline void selector_rounds(device F *x,uint length,device ulong *chain,device F *out,device F *terminal,
    device F *coords,threadgroup F (&sums)[5][128],threadgroup F &point,uint lane){
    for(uint h=length/2,r=0;h;h>>=1,r++){
        F acc[5]={};
        for(uint j=lane;j<h;j+=128){
            F c[6]={word(1)};
            for(uint k=0;k<5;k++){
                F a=x[k*length+j],d=field_sub(x[k*length+j+h],a);
                for(uint n=k+1;n;n--)c[n]=field_add(times(c[n],a),times(c[n-1],d));
                c[0]=times(c[0],a);
            }
            acc[0]=field_add(acc[0],c[0]);for(uint n=1;n<5;n++)acc[n]=field_add(acc[n],c[n+1]);
        }
        for(uint n=0;n<5;n++)sums[n][lane]=acc[n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint d=64;d;d>>=1){
            if(lane<d)for(uint n=0;n<5;n++)sums[n][lane]=field_add(sums[n][lane],sums[n][lane+d]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(!lane){
            ulong s[25]={};for(uint k=0;k<4;k++)s[k]=chain[k];
            for(uint k=0;k<5;k++){F v=sums[k][0];out[5*r+k]=v;ulong2 f=as_type<ulong2>(v);s[4+2*k]=f.x;s[5+2*k]=f.y;}
            head_hash(s,14);for(uint k=0;k<4;k++)chain[k]=s[k];coords[r]=point=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=lane;j<h;j+=128)for(uint k=0;k<5;k++){device F *v=x+k*length+j;*v=fold(*v,v[h],point);}
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
    if(lane<4)terminal[lane]=x[length*(lane+1)];
}
kernel void silu_select_rounds(device F *x,device ulong *chain,device F *out,device F *coords,
                               constant uint &unused,uint lane [[thread_index_in_threadgroup]]){
    threadgroup F sums[5][128],point;selector_rounds(x,4096,chain,out+123,out+183,coords,sums,point,lane);
}

// Terminal instance shared by both schedules: six 256-column degree-64 blocks.
kernel void terminal_images(device const char *w,device const F *key,device const F *eq,device F *images,
                            constant uint &live,uint i [[thread_position_in_grid]]){
    uint tile=i/1920,output=i%1920,block=output/320,part=output/64%5,k=output%64;
    ByteDot acc={};
    for(uint c=16*tile;c<16*(tile+1);c++){
        uint start=(block*256+c)*64;if(start>=live)break;
        if(!part)acc.add(eq[c],w[start+k]);
        else for(uint j=0;j<64;j++){
            int v=w[start+j];
            if(v)acc.add(key[((part-1)*256+c)*64+((k-j)&63)],j>k?-v:v);
        }
    }
    images[i]=acc.value();
}
kernel void terminal_image_sum(device const F *parts,device F *out,constant uint &tiles,
    uint i [[thread_position_in_grid]]){
    F sum=0;for(uint t=0;t<tiles;t++)sum=field_add(sum,parts[t*1920+i]);out[i]=sum;
}
kernel void terminal_bind(device const F *image,device const Channel *prior,device Channel *ch,
                          device const ulong *point,device const ulong *opening,device ulong *digests,
                          constant uint &unused,uint lane [[thread_position_in_grid]]){
    if(lane>=2)return;uint n=lane?256:64;
    // SHA3 domain "akita-pcs/field-digest/v8", padded to 32 bytes.
    ulong s[25]={0x63702d6174696b61ul,0x2d646c6569662f73ul,0x762f747365676964ul,0x38ul};
    uint at=4;device const ulong *fields=(device const ulong*)(image+5*320+lane*64);
    for(uint k=0;k<2*n;k++){s[at++]^=fields[k];if(at==17){permutation(s);at=0;}}
    head_hash(s,at);for(uint k=0;k<4;k++)digests[lane*4+k]=s[k];
    if(!lane){
        Channel c=*prior;for(uint j=0;j<34;j++)absorb_word(c,point[j]);
        for(uint j=0;j<2;j++)absorb_word(c,opening[j]);
        for(uint b=0;b<5;b++)for(uint j=0;j<128;j++)absorb_word(c,((device const ulong*)(image+b*320))[j]);
        for(uint j=0;j<4;j++)absorb_word(c,s[j]);*ch=c;
    }
}
inline ulong shell_bit(device const ulong *bits,uint j){return (bits[j/64]>>(j%64))&1;}
inline ulong unrank64(ulong rank,uint n,uint k,device const ulong *choose){
    ulong mask=0;
    while(k){--n;ulong v=choose[n*32+k];if(v<=rank){mask|=1ul<<n;rank-=v;k--;}}
    return mask;
}
kernel void terminal_candidates(device const ulong *bits,device const ulong *choose,device const long *cosine,
                                device char *pool,device uint *valid,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.x)return;bool filtered=cfg.y==11;uint w=31+cfg.y,start=i*(filtered?131:128);ulong rem=0,quotient=0;
    for(int j=filtered?88:86;j>=0;j--){rem=2*rem+shell_bit(bits,start+w+j);quotient*=2;
        if(rem>=1777090076065542336ul){rem-=1777090076065542336ul;quotient++;}}
    valid[i]=0;if(quotient>=choose[33*32+cfg.y])return;
    ulong ones=unrank64(rem,64,31,choose),twos=unrank64(quotient,33,cfg.y,choose);
    uint skip=0,p=0,d=31;char coin[64];
    for(uint j=0;j<64;j++){
        int c=0;if((ones>>j)&1)c=shell_bit(bits,start+p++)?-1:1;
        else if((twos>>skip++)&1)c=shell_bit(bits,start+d++)?-2:2;
        coin[j]=c;
    }
    for(uint k=1;filtered&&k<64;k+=2){
        long x=0,y=0;for(uint j=0;j<64;j++){x+=coin[j]*cosine[(j*k)&127];y+=coin[j]*cosine[(j*k+96)&127];}
        ulong a=abs(x)+53,b=abs(y)+53,lo=a*a,hi=mulhi(a,a)+mulhi(b,b)+ulong(lo+b*b<lo);
        if(hi>(324ul<<32)||(hi==(324ul<<32)&&lo+b*b!=0))return;
    }
    for(uint j=0;j<64;j++)pool[64*i+j]=coin[j];valid[i]=1;
}
kernel void terminal_choose(device const uint *valid,device const char *pool,device char *coins,device uint *status,
                            constant uint2 &size,uint lane [[thread_position_in_grid]]){
    if(lane>=64)return;uint n=0;
    for(uint i=0;i<size.x&&n<size.y;i++)if(valid[i])coins[(n++)*64+lane]=pool[i*64+lane];
    if(!lane)status[2]=n!=size.y;
}
kernel void terminal_response(device const char *w,device const char *coins,device int *z,device ulong2 *stats,
                              constant uint &live,uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint i=g*128+lane,k=i%64;int sum=0;
    for(uint b=0;b<6;b++){
        uint start=b*16384+(i-k);if(start>=live)break;
        for(uint j=0;j<64;j++){int v=coins[b*64+((k-j)&63)]*w[start+j];sum+=j>k?-v:v;}
    }
    z[i]=sum;uint code=(uint(sum)<<1)^uint(sum>>31);
    threadgroup ulong2 sh[128];sh[lane]=ulong2(sum*sum,9+(code>>8));threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)sh[lane]+=sh[lane+n];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)stats[g]=sh[0];
}
kernel void terminal_pack(device const int *z,device const ulong2 *stats,device uchar *payload,device uint *status,
                          constant uint &unused,uint lane [[thread_index_in_threadgroup]]){
    threadgroup uint offset[129];ulong norm=0;uint bits=0;
    for(uint i=0;i<128;i++){norm+=stats[i].x;if(i==lane)offset[lane]=bits;bits+=stats[i].y;}
    if(!lane){status[3]=(bits+7)/8;status[2]|=norm>1668080247ul||bits>24576*8;offset[128]=bits;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(bits>24576*8)return;
    // Each lane owns complete bytes. At most one preceding block supplies its first bits.
    uint begin=(offset[lane]+7)/8,end=(offset[lane+1]+7)/8,idx=lane*128,bit=offset[lane],acc=0,n=0;
    for(uint j=idx;j<16384 && bit<end*8;j++){
        uint code=(uint(z[j])<<1)^uint(z[j]>>31),q=code>>8;
        for(uint b=0;b<q+9;b++,bit++){
            if(bit<begin*8)continue;if(bit>=end*8)break;
            acc|=(b<q?1u:b==q?0u:(code>>(b-q-1))&1u)<<n;
            if(++n==8){payload[bit/8]=acc;acc=0;n=0;}
        }
    }
    if(n)payload[end-1]=acc;
}
kernel void copy_channel(device const Channel *src,device Channel *dst,constant uint &unused,uint i [[thread_position_in_grid]]){
    if(!i)*dst=*src;
}

kernel void recursive_response(device const char *w,device const char *coins,device char *digits,
                               device int *raw,device atomic_uint *error,device const uint *ends,
                               constant uint4 &shape,uint i [[thread_position_in_grid]]){
    uint d=shape.x,cols=shape.y,depth=shape.z>>8,bits=shape.z&255,chunk=i/(cols*d);
    uint col=(i/d)%cols,k=i%d,base=1u<<bits;int z=0;
    for(uint block=ends[chunk];block<ends[chunk+1];block++){
        uint start=(block*cols+col)*d;if(start>=shape.w)break;
        for(uint s=0;s<64;s++){
            uint shift=s*(d/64);int v=coins[block*64+s]*w[start+((k-shift)&(d-1))];
            z+=shift>k?-v:v;
        }
    }
    raw[i]=z;
    for(uint j=0;j<depth;j++){
        int v=int((uint(z)+base/2)&(base-1))-int(base/2);
        digits[((chunk*cols+col)*depth+j)*d+k]=char(v);z=(z-v)/int(base);
    }
    if(z)atomic_store_explicit(error,1u,memory_order_relaxed);
}

kernel void recursive_quotients(device const char *coins,device const F *eval,device const F *inner,
    device const F *key,device const int *z,device F *out,constant uint4 &cfg,
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint d=cfg.x,c=cfg.y,r=cfg.z,b=cfg.w,role=row<64?0:1+(row-64)/d;
    uint degree=role?d:64,k=role?(row-64)%d:row;
    F sum=0;
    for(uint i=lane;i<b*64;i+=128){
        uint shift=(i%64)*(degree/64); int coin=coins[i];
        if(shift<=k||!coin)continue;
        uint j=degree+k-shift;
        F v=role?inner[((i/64)*r+role-1)*d+j]:eval[(i/64)*64+j];
        v=scale_word(v,abs(coin));sum=coin<0?field_sub(sum,v):field_add(sum,v);
    }
    if(role)for(uint j=lane;j<c*d;j+=128){
        uint t=j%d;if(t<=k)continue;
        int h=0;for(uint chunk=0;chunk<8;chunk++)h+=z[chunk*c*d+j];
        F v=scale_word(key[((role-1)*c+j/d)*d+d+k-t],abs(h));
        sum=h<0?field_add(sum,v):field_sub(sum,v);
    }
    threadgroup F part[128];part[lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(lane<n)part[lane]=field_add(part[lane],part[lane+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)out[row]=part[0];
}

// Each byte selects one of 32 public values of d(d+1). Build the product
// tree for those values once; never expand eight witness columns in round zero.
kernel void recursive_range_table(device F *lut,constant uint &unused,uint k [[thread_position_in_grid]]){
    if(k>=32)return;
    F x=word(k*(k+1)),subproduct[2]={word(1),word(1)};
    for(uint j=0;j<8;j++){
        F v=word(1);for(uint t=4*j;t<4*j+4;t++)v=times(v,field_sub(x,word(t*(t+1))));
        lut[k*11+2+j]=v;subproduct[j/4]=times(subproduct[j/4],v);
    }
    lut[k*11]=subproduct[0];lut[k*11+1]=subproduct[1];lut[k*11+10]=x;
}
kernel void recursive_range_weights(device const F *gamma,device F *weights,
    constant uint &stage,uint i [[thread_position_in_grid]]){
    if(i)return;
    F w=word(1);weights[0]=w;
    if(stage==0)return;
    if(stage==1){weights[1]=*gamma;return;}
    F c[5]={};for(uint j=0;j<(stage==3?4u:8u);j++){
        F p[5]={word(1)};
        for(uint t=0;t<4;t++){
            F root=word((4*j+t)*(4*j+t+1));
            for(int k=int(t)+1;k>=0;k--)p[k]=field_sub(k?p[k-1]:F(0),times(p[k],root));
        }
        for(uint k=0;k<5;k++)c[k]=field_add(c[k],times(w,p[k]));
        w=times(w,*gamma);
    }
    for(uint k=0;k<5;k++)weights[k]=c[k];
}
inline F recursive_lane(device const char *w,device const F *lut,device const F *bound,
                        uint i,uint lane,uint4 cfg){
    uint lanes=cfg.w>>8,stage=cfg.w&3;
    if(cfg.z)return bound[i*lanes+lane];
    int d=i<cfg.y?w[i]:0;
    return lut[(d<0?-1-d:d)*11+(stage==0?0:stage==1?2:10)+lane];
}
kernel void recursive_range_terms(device const char *w,device const F *lut,device const F *bound,
    device const F *basis,device const F *weights,device Quartic *out,constant uint4 &cfg,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint pairs=cfg.x,rounds=ctz(pairs)+cfg.z+1,high=1u<<(rounds-rounds/2),low=max(1u,pairs/high);
    uint stage=cfg.w&3,arity=stage?4:2,lanes=cfg.w>>8;
    Quartic acc={};
    for(uint i=group*512+lane;i<min(pairs,(group+1)*512);i+=128){
        F scale=basis[min(high,pairs)+i/low];if(low>1)scale=times(scale,basis[2*high+low+i%low]);
        F x[8],dx[8];bool same=true;
        for(uint j=0;j<lanes;j++){x[j]=recursive_lane(w,lut,bound,2*i,j,cfg);
            dx[j]=field_sub(recursive_lane(w,lut,bound,2*i+1,j,cfg),x[j]);same&=all(dx[j]==0u);}
        if(same)continue;
        for(uint start=0;start<lanes;start+=arity){
            F p[5]={};p[0]=stage==2?weights[4]:word(1);
            for(uint j=0;j<arity;j++){
                uint t=stage==2?0:start+j;
                for(int k=int(j)+1;k>=0;k--)p[k]=field_add(times(p[k],x[t]),k?times(p[k-1],dx[t]):F(0));
                if(stage==2)p[0]=field_add(p[0],weights[3-j]);
            }
            F v=stage==1?times(scale,weights[start/arity]):scale;
            acc=plus4(acc,{times(v,p[1]),times(v,p[2]),times(v,p[3]),times(v,p[4])});
        }
    }
    threadgroup Quartic part[128];sum4(part,acc,lane);if(!lane)out[group]=part[0];
}
kernel void recursive_range_fold(device const char *w,device const F *lut,device const F *bound,
    device F *dst,device const F *point,constant uint4 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.x)return;uint lanes=cfg.w>>8;
    for(uint j=0;j<lanes;j++){F a=recursive_lane(w,lut,bound,2*i,j,cfg),b=recursive_lane(w,lut,bound,2*i+1,j,cfg);
        dst[i*lanes+j]=all(a==b)?a:field_add(a,times(*point,field_sub(b,a)));}
}

// Project each shared value head once per key position, then pair it with each query head's weight.
kernel void attention_factors(device const int *weights,device const int *values,device const F *channels,
    device Pair *work,constant uint3 &shape,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint t=group/8,kv=group%8;
    threadgroup Pair sh[128];
    F v=t<=shape.y?signed_scale(channels[lane],values[(t*8+kv)*128+lane]):F(0);
    reduce(sh,{v,F(0)},lane);
    if(lane<2){
        uint head=2*kv+lane;
        F w=t<=shape.y?word(uint(weights[(shape.y*16+head)*shape.x+t])):F(0);
        work[head*shape.z+t]={w,sh[0].zero};
    }
}
inline void pair_sumcheck(device Pair *ab,uint length,device ulong *digest,device Pair *messages,
    device F *coords,threadgroup Pair *part,threadgroup F &point,uint lane){
    for(uint halfn=length/2,r=0;halfn;halfn/=2,r++){
        Pair msg={};
        for(uint t=lane;t<halfn;t+=128){
            Pair a=ab[t],b=ab[t+halfn];msg=combine(msg,product(a.zero,a.quadratic,b.zero,b.quadratic));
        }
        reduce(part,msg,lane);
        if(!lane){point=absorb(digest,messages+r,part[0]);if(coords)coords[r]=point;}
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
        for(uint t=lane;t<halfn;t+=128){
            Pair a=ab[t],b=ab[t+halfn];ab[t]={fold(a.zero,b.zero,point),fold(a.quadratic,b.quadratic,point)};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    }
}
kernel void attention_product(device Pair *work,device const int *context,device const F *channels,
    device const ulong *parent,device const F *incoming,device F *records,device F *division,
    constant uint3 &shape,uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    device Pair *ab=work+head*shape.y;device F *out=records+head*shape.z;
    threadgroup Quartic sh[128];threadgroup Pair part[128];threadgroup F beta,point;
    division[head*135+lane]=channels[lane];
    Quartic sum={};
    for(uint t=lane;t<shape.y;t+=128){
        Pair v=ab[t];sum.a=field_add(sum.a,v.zero);sum.b=field_add(sum.b,times(v.zero,v.quadratic));
    }
    sum.c=signed_scale(channels[lane],context[(shape.x*16+head)*128+lane]);
    sum4(sh,sum,lane);
    device ulong *digest=(device ulong*)(out+5);
    if(!lane){
        out[0]=sh[0].a;out[1]=sh[0].c;out[2]=field_sub(sh[0].b,times(out[0],out[1]));
        ulong s[25]={};for(uint j=0;j<4;j++)s[j]=parent[j];
        s[4]=0x31762d7670ul;s[5]=head;s[6]=shape.x;
        for(uint j=0;j<2;j++)s[7+j]=as_type<ulong2>(*incoming)[j];
        for(uint j=0;j<6;j++)s[9+j]=((device ulong*)out)[j];
        head_hash(s,15);beta=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
        for(uint j=0;j<4;j++)digest[j]=s[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint t=lane;t<shape.y;t+=128)ab[t].quadratic=field_add(ab[t].quadratic,beta);
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    uint rounds=ctz(shape.y);
    pair_sumcheck(ab,shape.y,digest,(device Pair*)(out+7),out+7+2*rounds,part,point,lane);
    if(!lane){out[3]=ab[0].zero;out[4]=field_sub(ab[0].quadratic,beta);}
}

// Every query head has its own time point. The two query heads sharing V use the same public weight rows.
kernel void value_basis(device const F *records,device F *basis,constant uint2 &shape,uint i [[thread_position_in_grid]]){
    if(i>=16*shape.x)return;
    uint t=i%shape.x,r=ctz(shape.x);device const F *coords=records+(i/shape.x)*shape.y+7+2*r;
    F e=word(1);for(uint j=0;j<r;j++)e=times(e,(t&(shape.x>>(j+1)))?coords[j]:field_sub(word(1),coords[j]));
    basis[i]=e;
}
kernel void value_factors(device const int *normalized,device const int *remainder,device const short *weight,
    device const F *basis,device const F *channels,device Pair *work,device F *partial,
    constant uint2 &shape,uint i [[thread_position_in_grid]]){
    uint h=i/1024,j=i%1024,channel=(h/2)*128;F x=F(0),w=F(0),rem=F(0);
    for(uint t=0;t<=shape.x;t++){
        F e=basis[h*shape.y+t];x=field_add(x,signed_scale(e,normalized[t*1024+j]));
        if(j<128)rem=field_add(rem,signed_scale(e,remainder[t*1024+channel+j]));
    }
    for(uint c=0;c<128;c++)w=field_add(w,signed_scale(channels[c],weight[(channel+c)*1024+j]));
    if(j<128)partial[h*128+j]=times(channels[j],rem);
    work[i]={x,w};
}
kernel void value_product(device Pair *work,device const F *partial,device F *records,constant uint2 &shape,
    uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    device F *row=records+head*shape.y,*out=row+7+3*ctz(shape.x);
    device ulong *digest=(device ulong*)(row+5);threadgroup Pair sh[128];threadgroup F point;
    reduce(sh,{partial[head*128+lane],F(0)},lane);
    if(!lane){
        out[0]=sh[0].zero;ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];
        s[4]=0x31762d6a727076ul;
        for(uint j=0;j<2;j++){s[5+j]=as_type<ulong2>(row[3])[j];s[7+j]=as_type<ulong2>(row[4])[j];s[9+j]=as_type<ulong2>(out[0])[j];}
        head_hash(s,11);for(uint j=0;j<4;j++)digest[j]=s[j];
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    device Pair *ab=work+head*1024;pair_sumcheck(ab,1024,digest,(device Pair*)(out+2),row+260+20*ctz(shape.x),sh,point,lane);
    if(!lane)out[1]=ab[0].zero;
}

kernel void attention_digits(device const int *weights,device const int *values,device const int *context,device const uint *positions,
    device uchar *digits,constant uint &tokens,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint pos=positions[group/16],h=group%16;device const int *p=weights+(pos*16+h)*tokens;
    threadgroup ulong scratch[128];ulong mass=0;
    for(uint t=lane;t<=pos;t+=128)mass+=p[t];
    scratch[lane]=mass;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=64;step;step/=2){if(lane<step)scratch[lane]+=scratch[lane+step];threadgroup_barrier(mem_flags::mem_threadgroup);}
    mass=scratch[0];long raw=0;
    for(uint t=0;t<=pos;t++)raw+=long(p[t])*values[(t*8+h/2)*128+lane];
    division_digits(raw,mass,context[(pos*16+h)*128+lane],digits+(group*128+lane)*37);
}
kernel void attention_coefficients(device const ulong *digest,device const F *records,device F *division,device const ulong *queries,
    constant uint2 &cfg,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup F mix[5];if(lane<5){ulong s[25]={};for(uint j=0;j<4;j++)s[j]=group<24*cfg.x?digest[j]:queries[j];
        s[4]=(group<16*cfg.x?38*cfg.x+group*5:group<24*cfg.x?374*cfg.x+(group-16*cfg.x)/8*5:(group-24*cfg.x)*5)+lane;head_hash(s,5);mix[lane]=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane)return;
    F q=mix[0],span=mix[1],rem=mix[2],gap=mix[3],flag=mix[4];
    bool even=!((group<16*cfg.x?records[group*cfg.y].x:division[group*135+128].x)&1);F tag=field_sub(flag,scale_word(span,0xffffffe));
    device F *w=division+group*135+128;w[0]=field_add(q,span);w[1]=span;w[2]=field_add(rem,gap);w[3]=gap;
    w[4]=field_sub(field_add(tag,q),even?w[2]:F(0));w[5]=field_sub(field_sub(tag,scale_word(q,0xfffffff)),even?gap:F(0));w[6]=flag;
}

// Save the actual table address before Softmax overwrites scores with exponential weights.
inline uint2 gap_bounds(uint key){return uint2(key?64*key-32:0,key<4096?64*key+31:2*0xfffffffu);}
inline uint address_index(uchar4 k){return k.x+(uint(k.y)<<4)+(uint(k.z)<<8)+(uint(k.w)<<12);}
inline uint unpack8(ulong v){uint w=0;for(uint i=0;i<8;i++)w|=uint((v>>(8*i))&15)<<(4*i);return w;}
kernel void exp_keys(device const int *scores,device const uint *positions,device uchar4 *keys,device ulong *slack,
    device F *records,constant uint3 &cfg,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint pos=positions[group/16];device const int *row=scores+(pos*16+group%16)*cfg.x;threadgroup ulong maxima[128];
    ulong best=0;
    for(uint t=lane;t<=pos;t+=128)best=max(best,(ulong(uint(row[t])^0x80000000u)<<32)|(~t));
    maxima[lane]=best;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=64;s;s/=2){if(lane<s)maxima[lane]=max(maxima[lane],maxima[lane+s]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    int mx=as_type<int>(uint(maxima[0]>>32)^0x80000000u);
    if(!lane){
        // Round count is ceil(log2(pos+1)), including zero for a one-token prefix.
        device F *out=records+group*cfg.z+73+9*(pos?32-clz(pos):0);out[0]=signed_scale(word(1),mx);out[1]=word(~uint(maxima[0]));}
    for(uint t=lane;t<cfg.y;t+=128){
        uint gap=t<=pos?uint(mx-row[t]):0,key=min(4096u,(gap+32)/64),j=group*cfg.y+t;uint2 bounds=gap_bounds(key);
        keys[j]=uchar4(key&15,(key>>4)&15,(key>>8)&15,key>>12);
        ulong lo=0,hi=0;for(uint b=0;b<8;b++){lo|=ulong(((gap-bounds.x)>>(4*b))&15)<<(8*b);hi|=ulong(((bounds.y-gap)>>(4*b))&15)<<(8*b);}
        slack[2*j]=t<=pos?lo:0ul;slack[2*j+1]=t<=pos?hi:0ul;
    }
}
kernel void exp_bins(device const uchar4 *keys,device atomic_uint *bins,device uint *links,
    constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint h=i/cfg.z,t=i%cfg.z;if(h>=16||t>cfg.y)return;
    uint key=address_index(keys[h*cfg.x+t]);
    links[i]=atomic_exchange_explicit(bins+h*8192+key,t,memory_order_relaxed);
}
kernel void exp_table_pairs(device const uint *bins,device const uint *links,device const F *basis,
    device const uint *lut,device Pair *work,device const F *records,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint h=i/8192,key=i%8192,time=cfg.x;F weight=F(0);
    for(uint t=bins[i];t!=~0u;t=links[h*time+t])weight=field_add(weight,basis[h*time+t]);
    F table=F(0);if(key<=4096){
        uint2 b=gap_bounds(key);device const F *mix=records+h*cfg.y+73+9*ctz(time)+5;
        table=field_add(field_add(scale_word(mix[0],b.x),scale_word(mix[1],b.y-b.x)),field_add(mix[2],key<4096?word(lut[key]):F(0)));
    }work[i]={weight,table};
}
kernel void exp_sumcheck(device Pair *work,device F *records,constant uint2 &cfg,uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.x);device F *row=records+head*cfg.y,*exp=row+29+3*r;
    device ulong *digest=(device ulong*)(row+5);threadgroup Pair sh[128];threadgroup F point;
    device Pair *ab=work+head*8192;pair_sumcheck(ab,8192,digest,(device Pair*)exp,exp+27,sh,point,lane);
    if(!lane)exp[26]=ab[0].zero;
}
kernel void exp_select(device const uchar4 *keys,device const F *basis,device F *records,device F *scratch,device F *meta,
    constant uint4 &cfg,uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint len=cfg.z,r=ctz(len);device F *row=records+head*cfg.w,*exp=row+29+3*r,*x=scratch+head*5*len;
    threadgroup F lut[64],sums[5][128],point;
    if(lane<64){
        F e=word(1);for(uint k=0;k<4;k++){uint b=(lane/16)*4+k;F v=b<13?exp[27+12-b]:F(0);
            e=times(e,((lane>>k)&1)?v:field_sub(word(1),v));}lut[lane]=e;
    }
    device ulong *digest=(device ulong*)(row+5);
    if(!lane){ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];
        for(uint j=0;j<2;j++)s[4+j]=as_type<ulong2>(exp[26])[j];head_hash(s,6);for(uint j=0;j<4;j++)digest[j]=s[j];}
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint t=lane;t<len;t+=128){
        x[t]=basis[head*len+t];uchar4 key=keys[head*cfg.x+t];
        for(uint j=0;j<4;j++)x[(j+1)*len+t]=t<=cfg.y?lut[j*16+key[j]]:F(0);
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    selector_rounds(x,len,digest,exp+40,exp+40+5*r,exp+44+5*r,sums,point,lane);
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    device F *m=meta+head*(45+2*cfg.x);
    if(lane<4)m[lane]=exp[40+5*r+lane];
    if(lane<2)m[4+lane]=row[73+9*r+3+lane];
    if(lane<16)m[6+lane]=lane<13?exp[27+12-lane]:F(0);
    for(uint t=lane;t<cfg.x;t+=128){F e=t<=cfg.y?word(1):F(0);
        for(uint j=0;j<r;j++){F v=exp[44+5*r+j];e=times(e,t&(len>>(j+1))?v:field_sub(word(1),v));}
        m[45+t]=e;m[45+cfg.x+t]=t<=cfg.y?basis[head*len+t]:F(0);
    }
}

inline F key_mix(device const ulong *digest,uint i);
kernel void exp_mix(device const ulong *digest,device F *meta,constant uint2 &cfg,
    uint i [[thread_position_in_grid]]){
    uint h=i/8,j=i%8;if(h>=16*cfg.x)return;
    device F *m=meta+h*(45+2*cfg.y);
    if(j<6){m[22+j]=key_mix(digest,118*cfg.x+h*6+j);return;}
    uint side=j-6,at=214*cfg.x+10*h+5*side,bound=side?0xfffffffu:0xffffffffu;
    F q=key_mix(digest,at),span=key_mix(digest,at+1),rem=key_mix(digest,at+2),gap=key_mix(digest,at+3),flag=key_mix(digest,at+4);
    F tag=field_sub(field_sub(flag,gap),scale_word(span,bound-1));
    device F *w=m+28+7*side;
    w[0]=field_add(q,span);w[1]=span;w[2]=field_add(rem,gap);w[3]=gap;
    w[4]=field_sub(field_add(tag,q),rem);w[5]=field_sub(tag,scale_word(q,bound));w[6]=flag;
}
kernel void exp_interval(device const uchar4 *keys,device const ulong *slack,device const F *basis,device F *records,
    constant uint4 &cfg,uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.z);device F *row=records+h*cfg.w,*out=row+73+9*r;threadgroup Quartic sh[128];Quartic sum={};
    for(uint t=lane;t<=cfg.y;t+=128){
        uint j=h*cfg.x+t;uint2 bounds=gap_bounds(address_index(keys[j]));
        uint lo=unpack8(slack[2*j]),hi=unpack8(slack[2*j+1]);F e=basis[h*cfg.z+t];
        sum=plus4(sum,{e,scale_word(e,bounds.x+lo),scale_word(e,lo),scale_word(e,hi)});
    }
    sum4(sh,sum,lane);if(lane)return;out[2]=field_sub(times(out[0],sh[0].a),sh[0].b);out[3]=sh[0].c;out[4]=sh[0].d;
    device ulong *digest=(device ulong*)(row+5);ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];s[4]=0x31762d707865ul;
    for(uint j=0;j<2;j++){s[5+j]=as_type<ulong2>(row[3])[j];s[7+j]=as_type<ulong2>(row[8+3*r])[j];}
    head_hash(s,9);ulong a[25]={};for(uint j=0;j<4;j++)a[j]=s[j];
    for(uint j=0;j<10;j++)a[4+j]=((device ulong*)out)[j];head_hash(a,14);for(uint j=0;j<4;j++)digest[j]=a[j];
    for(uint i=0;i<3;i++){ulong m[25]={};for(uint j=0;j<4;j++)m[j]=a[j];m[4]=i;head_hash(m,5);out[5+i]=field_add(as_type<F>(ulong2(m[0],m[1])),F(0));}
}

kernel void score_product(device const int *query,device const int *keys,device const F *basis,
    device F *records,device Pair *scratch,device const short2 *remainders,device F *meta,constant uint4 &cfg,
    uint h [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.y);device F *row=records+h*cfg.z,*out=row+81+9*r;
    device const int *q=query+h*128,*key=keys+(h/2)*128;
    device ulong *digest=(device ulong*)(row+5);
    uint at=row[74+9*r].x;threadgroup Quartic sums[128];threadgroup Pair partial[128];
    threadgroup F point,mix;Quartic local={};
    for(uint t=lane;t<=cfg.x;t+=128){
        short2 rem=remainders[h*cfg.w+t];int rem1=rem.x,rem2=rem.y;
        F e=basis[h*cfg.y+t];local.a=field_add(local.a,signed_scale(e,rem1));local.b=field_add(local.b,signed_scale(e,rem2));
        if(t==at){local.c=signed_scale(word(1),rem1);local.d=signed_scale(word(1),rem2);}
    }
    sum4(sums,local,lane);
    if(!lane){
        out[0]=sums[0].a;out[1]=sums[0].b;out[2]=sums[0].c;out[3]=sums[0].d;
        device F *v=meta+h*(45+2*cfg.w)+42;v[0]=row[75+9*r];v[1]=out[0];v[2]=out[1];
        // Hash in two Keccak blocks, matching the verifier's 168-byte input.
        ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];s[4]=0x3165726f63736b71ul;
        device ulong *term=(device ulong*)(row+69+8*r);
        for(uint j=0;j<8;j++)s[5+j]=term[j];
        for(uint j=0;j<4;j++)s[13+j]=((device ulong*)out)[j];
        permutation(s);
        for(uint j=0;j<4;j++)s[j]^=((device ulong*)out)[4+j];
        head_hash(s,4);for(uint j=0;j<4;j++)digest[j]=s[j];mix=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    F k=signed_scale(mix,key[at*1024+lane]);
    for(uint t=0;t<=cfg.x;t++)k=field_add(k,signed_scale(basis[h*cfg.y+t],key[t*1024+lane]));
    device Pair *ab=scratch+128*h;ab[lane]={signed_scale(word(1),q[lane]),k};
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    pair_sumcheck(ab,128,digest,(device Pair*)(out+4),out+20,partial,point,lane);
    if(!lane){out[18]=ab[0].zero;out[19]=ab[0].quadratic;out[27]=mix;}
}

// Transpose the public rotation against the incoming channel evaluation. One scratch buffer
// serves both branches and all heads; K is zero padded outside the causal prefix.
kernel void rotation_factors(device const int *x,device const int *y,device const int2 *table,device const F *basis,
    device const F *row,device Pair *work,device F *sums,constant uint4 &cfg,
    uint t [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    device const F *qk=row+81+9*ctz(cfg.y);
    uint token=cfg.z?t:cfg.x, offset=cfg.z?t*1024:0;
    threadgroup F ch[128];F e=word(1);
    for(uint b=0;b<7;b++){F v=qk[20+b];e=times(e,(j&(64>>b))?v:field_sub(word(1),v));}
    ch[j]=e;threadgroup_barrier(mem_flags::mem_threadgroup);
    Pair term={};F rem=F(0);
    if(token<=cfg.x){
        int2 cs=table[64*token+j%64];int a=x[offset+j],b=x[offset+(j^64)];
        F w=cfg.z?field_add(basis[t],t==row[74+9*ctz(cfg.y)].x?qk[27]:F(0)):word(1);
        long raw=long(a)*cs.x+long(b)*(j<64?-cs.y:cs.y);
        rem=signed_scale(times(e,w),int(raw-long(y[offset+j])*16384));
        term={signed_scale(word(1),a),times(w,field_add(signed_scale(e,cs.x),signed_scale(ch[j^64],j<64?cs.y:-cs.y)))};
    }
    work[t*128+j]=term;threadgroup Pair part[128];reduce(part,{rem,F(0)},j);
    if(!j)sums[t]=part[0].zero;
}
kernel void rotation_product(device Pair *work,device const F *sums,device F *row,constant uint3 &cfg,
    uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.x),n=cfg.z;device F *qk=row+81+9*r,*out=qk+28+cfg.y*16;
    threadgroup Pair part[128];threadgroup F point;F rem=F(0);
    for(uint i=j;i<n;i+=128)rem=field_add(rem,sums[i]);reduce(part,{rem,F(0)},j);
    device ulong *digest=(device ulong*)(row+5);
    if(!j){out[0]=part[0].zero;ulong s[25]={};for(uint i=0;i<4;i++)s[i]=digest[i];
        s[4]=0x31306b712d746f72ul;
        for(uint i=0;i<2;i++){s[5+i]=as_type<ulong2>(qk[18])[i];s[7+i]=as_type<ulong2>(qk[19])[i];s[9+i]=as_type<ulong2>(out[0])[i];}
        head_hash(s,11);for(uint i=0;i<4;i++)digest[i]=s[i];}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    pair_sumcheck(work,128*n,digest,(device Pair*)(out+1),cfg.y?row+194+11*r:row+141+11*r,part,point,j);
    if(!j)out[1+2*(7+ctz(n))]=work[0].zero;
}

inline F channel_basis(device const F *coords,uint j){
    F e=word(1);for(uint i=0;i<7;i++)e=times(e,(j&(64>>i))?coords[i]:field_sub(word(1),coords[i]));return e;
}
kernel void query_norm(device const int *x,device const int *normalized,device const int *weight,
    device F *row,device Pair *work,device F *division,device F *statement,device F *rotation,constant uint &time,uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(time);device F *coords=row+141+11*r,*out=coords+7;device ulong *digest=(device ulong*)(row+5);
    threadgroup Pair part[128];threadgroup F mix,point;threadgroup ulong den;
    int a=x[j]; F eq=channel_basis(coords,j);division[j]=eq;if(j<7)statement[j]=coords[j];
    device F *qk=row+81+9*r;rotation[j]=channel_basis(qk+20,j);
    if(j<7)statement[19+j]=qk[20+j];if(!j){rotation[128]=word(16384);statement[26]=qk[18];statement[27]=qk[28];}
    reduce(part,{as_type<F>(ulong2(ulong(long(a)*a),0)),F(0)},j);
    if(!j){
        ulong sum=as_type<ulong2>(part[0].zero).x,sq=(sum+64)/128+268;
        ulong d=ulong(sqrt(float(sq)));while((d+1)*(d+1)<=sq)d++;while(d*d>sq)d--;den=d;division[128]=word(uint(d));out[0]=part[0].zero;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduce(part,{signed_long(eq,long(a)*weight[j]-long(den)*normalized[j]),F(0)},j);
    if(!j){
        out[1]=part[0].zero;statement[7]=row[124+9*r];statement[8]=out[0];statement[9]=out[1];
        ulong s[25]={};for(uint i=0;i<4;i++)s[i]=digest[i];
        s[4]=0x736d727972657571ul;
        for(uint i=0;i<2;i++){s[5+i]=as_type<ulong2>(row[124+9*r])[i];s[7+i]=as_type<ulong2>(coords[-1])[i];
            s[9+i]=as_type<ulong2>(out[0])[i];s[11+i]=as_type<ulong2>(out[1])[i];}
        head_hash(s,13);for(uint i=0;i<4;i++)digest[i]=s[i];mix=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    F v=signed_scale(word(1),a);work[j]={v,field_add(v,signed_scale(times(eq,mix),weight[j]))};
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    pair_sumcheck(work,128,digest,(device Pair*)(out+2),out+39,part,point,j);
    if(!j)out[16]=work[0].zero;
}
kernel void projection_factors(device const int *input,device const short *weight,device const F *row,device Pair *work,
    device const F *basis,constant uint3 &cfg,uint j [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.x);threadgroup F eq[128];eq[lane]=channel_basis(row+(cfg.y?231+20*r:187+11*r),lane);threadgroup_barrier(mem_flags::mem_threadgroup);
    F w=F(0);for(uint c=0;c<128;c++)w=field_add(w,signed_scale(eq[c],weight[c*1024+j]));
    F x=F(0);if(cfg.y){for(uint t=0;t<=cfg.z;t++)x=field_add(x,signed_scale(basis[t],input[t*1024+j]));}
    else x=signed_scale(word(1),input[j]);work[j]={x,w};
}
kernel void head_projection(device F *row,device Pair *work,device F *division,device F *statement,constant uint2 &cfg,uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.x);F projected=row[cfg.y?230+19*r:164+11*r];device F *out=row+(cfg.y?238+20*r:165+11*r);
    device ulong *digest=(device ulong*)(row+5);threadgroup Pair part[128];threadgroup F point;
    if(!cfg.y){device F *coords=row+187+11*r;division[j]=channel_basis(coords,j);if(j<7)statement[j]=coords[j];}
    F raw=F(0);for(uint k=j;k<1024;k+=128)raw=field_add(raw,times(work[k].zero,work[k].quadratic));
    reduce(part,{raw,F(0)},j);
    if(!j){
        out[0]=field_sub(part[0].zero,scale_word(projected,16384));
        if(!cfg.y){division[128]=word(16384);statement[7]=projected;statement[8]=out[0];}
        ulong s[25]={};
        for(uint i=0;i<4;i++)s[i]=digest[i];s[4]=cfg.y?0x6a72702d7379656bul:0x6a72707972657571ul;
        for(uint i=0;i<2;i++){s[5+i]=as_type<ulong2>(projected)[i];s[7+i]=as_type<ulong2>(out[0])[i];}
        head_hash(s,9);for(uint i=0;i<4;i++)digest[i]=s[i];
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    pair_sumcheck(work,1024,digest,(device Pair*)(out+1),row+270+20*r+10*cfg.y,part,point,j);
    if(!j)out[21]=work[0].zero;
}

// Fields in a key statistics row: time weight, reciprocal, divisor, numerator,
// rounding remainder, sum of squares, two square-root slacks, active-key mask.
inline F eq_index(device const F *point,uint n,uint t){
    F e=word(1);for(uint b=n;b;b--){F r=*point++;e=times(e,(t&(1u<<(b-1)))?r:field_sub(word(1),r));}return e;
}
inline F inverse_word(ulong d){
    // p-2 = 0xffffffffffffffffffffffff00005807 in the field used by Akita.
    F v=word(1),a=as_type<F>(ulong2(d,0));for(uint b=0;b<128;b++){if(b>=32||((0x5807u>>(b%32))&1))v=times(v,a);a=times(a,a);}return v;
}
inline void key_bind(device ulong *digest,ulong tag,device const F *values,uint count){
    ulong s[25]={};for(uint i=0;i<4;i++)s[i]=digest[i];s[4]=tag;uint at=5;
    for(uint i=0;i<2*count;i++){s[at++]^=((device const ulong*)values)[i];if(at==17){permutation(s);at=0;}}
    head_hash(s,at);for(uint i=0;i<4;i++)digest[i]=s[i];
}
inline F key_mix(device const ulong *digest,uint i){
    ulong s[25]={};for(uint j=0;j<4;j++)s[j]=digest[j];s[4]=i;head_hash(s,5);return field_add(as_type<F>(ulong2(s[0],s[1])),F(0));
}
// Common reduction for 128-channel head and 1024-channel residual RMSNorm.
kernel void norm_rows(device const int *raw,device const int *normalized,device const int *weights,
    device const F *coords,device F *work,constant uint4 &cfg,uint t [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.y),width=cfg.z;device F *z=work+9*t;bool live=t<=cfg.x;
    threadgroup Pair part[128];threadgroup uint divisor;
    ulong ss=0;for(uint i=j;live&&i<width;i+=128){long x=raw[t*cfg.w+i];ss+=ulong(x*x);}
    reduce(part,{as_type<F>(ulong2(ss,0)),F(0)},j);
    if(!j){
        ss=as_type<ulong2>(part[0].zero).x;ulong sq=ss/width+(ss%width>=width/2)+268,d=ulong(sqrt(float(sq)));
        while((d+1)*(d+1)<=sq)d++;while(d*d>sq)d--;divisor=uint(d);
        ulong lo=ss+width*268+width/2-width*d*d;
        z[0]=eq_index(coords,r,t);z[1]=live?inverse_word(uint(d)):F(0);z[2]=live?word(uint(d)):F(0);
        z[5]=part[0].zero;z[6]=live?as_type<F>(ulong2(lo,0)):F(0);z[7]=live?as_type<F>(ulong2(2*width*d+width-1-lo,0)):F(0);z[8]=word(live);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Pair q={};for(uint i=j;live&&i<width;i+=128){F e=eq_index(coords+r,ctz(width),i);long num=long(raw[t*cfg.w+i])*weights[i];
        q=combine(q,{signed_long(e,num),signed_long(e,num-long(divisor)*normalized[t*cfg.w+i])});}
    reduce(part,q,j);if(!j){z[3]=part[0].zero;z[4]=part[0].quadratic;}
}
inline F key_relation(thread const F *z,F a,F b,F c,uint width){
    F norm=times(z[1],field_add(field_sub(z[3],z[4]),times(a,z[2])));
    F lower=field_sub(field_add(z[5],scale_word(z[8],width*268+width/2)),field_add(scale_word(times(z[2],z[2]),width),z[6]));
    F span=field_sub(field_add(scale_word(z[2],2*width),scale_word(z[8],width-1)),field_add(z[6],z[7]));
    return field_add(norm,field_add(times(b,lower),times(c,span)));
}
template<uint N>inline void key_rounds(device F *work,uint n,device F *msgs,device F *points,device ulong *digest,
    threadgroup Quartic *part,threadgroup F &challenge,F a,F b,F c,uint j,uint width=128){
    for(uint halfn=n/2,rd=0;halfn;halfn/=2,rd++){
        Quartic acc={};
        for(uint i=j;i<halfn;i+=128){
            F z[N],v[N],d[N];for(uint k=0;k<N;k++){z[k]=work[N*i+k];v[k]=work[N*(i+halfn)+k];d[k]=field_sub(v[k],z[k]);}
            F p0,p2,p1;
            if constexpr(N==9){
                p0=key_relation(z,a,b,c,width);
                p2=field_sub(times(d[1],field_add(field_sub(d[3],d[4]),times(a,d[2]))),times(scale_word(b,width),times(d[2],d[2])));
                p1=field_sub(field_sub(key_relation(v,a,b,c,width),p0),p2);
            }else if constexpr(N==5){
                F yz=field_add(field_sub(z[3],z[4]),times(a,z[2])),dy=field_add(field_sub(d[3],d[4]),times(a,d[2]));
                p0=times(z[1],yz);p1=field_add(times(z[1],dy),times(d[1],yz));p2=times(d[1],dy);
            }else{p0=times(z[1],z[2]);p2=times(d[1],d[2]);p1=field_add(times(d[1],z[2]),times(z[1],d[2]));}
            acc=plus4(acc,{times(z[0],p0),field_add(times(z[0],p2),times(d[0],p1)),times(d[0],p2),F(0)});
        }
        sum4(part,acc,j);
        if(!j){device F *m=msgs+3*rd;m[0]=part[0].a;m[1]=part[0].b;m[2]=part[0].c;
            ulong s[25]={};for(uint k=0;k<4;k++)s[k]=digest[k];for(uint k=0;k<6;k++)s[4+k]=((device ulong*)m)[k];
            head_hash(s,10);for(uint k=0;k<4;k++)digest[k]=s[k];points[rd]=challenge=field_add(as_type<F>(ulong2(s[0],s[1])),F(0));}
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        for(uint i=j;i<N*halfn;i+=128)work[i]=fold(work[i],work[N*halfn+i],challenge);
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
}
kernel void key_division(device F *work,device F *row,constant uint &time,uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(time);device F *out=row+201+12*r;device ulong *digest=(device ulong*)(row+5);
    threadgroup Quartic sums[128];threadgroup F point,m[3];
    if(!j){key_bind(digest,0x746174732d79656bul,row+186+11*r,1);for(uint i=0;i<3;i++)m[i]=key_mix(digest,i);}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    key_rounds<9>(work,time,out,out+3*r+7,digest,sums,point,m[0],m[1],m[2],j);
    if(j<7)out[3*r+j]=work[1+j];
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(!j){key_bind(digest,0x736572617571736bul,out+3*r,7);out[4*r+7]=key_mix(digest,0);}
}
kernel void key_square_factors(device const int *raw,device const int *weights,device const F *row,device F *work,
    constant uint2 &cfg,uint t [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(cfg.y);device const F *coords=row+194+11*r,*out=coords+r+7,*tp=out+3*r+7;
    F x=t<=cfg.x?signed_scale(word(1),raw[t*1024+j]):F(0);
    device F *z=work+3*(t*128+j);z[0]=eq_index(tp,r,t);z[1]=x;
    z[2]=field_add(times(out[4*r+7],x),signed_scale(channel_basis(coords+r,j),weights[j]));
}
kernel void key_squares(device F *work,device F *row,constant uint &time,uint j [[thread_index_in_threadgroup]]){
    uint r=ctz(time),n=r+7;device F *out=row+209+16*r;
    threadgroup Quartic sums[128];threadgroup F point;
    key_rounds<3>(work,128*time,out,out+3*n+1,(device ulong*)(row+5),sums,point,F(0),F(0),F(0),j);
    if(!j)out[3*n]=work[1];
}

// Both the MLP skip and its normalized input use this residual row.
kernel void middle_norm(device const int *x,device const int *y,device const int *weights,device const F *skip_basis,
    device const F *hidden_point,device const ulong *parent,device F *row,device Pair *work,device F *division,constant uint &unused,
    uint j [[thread_index_in_threadgroup]]){
    device F *out=row+212;device ulong *digest=(device ulong*)(out+33);
    threadgroup Pair part[128];threadgroup ulong den;threadgroup F a,b,point;
    ulong sq=0;for(uint i=j;i<1024;i+=128)sq+=ulong(long(x[i])*x[i]);
    reduce(part,{as_type<F>(ulong2(sq,0)),F(0)},j);
    if(!j){out[0]=part[0].zero;ulong ss=as_type<ulong2>(out[0]).x,mean=ss/1024+(ss%1024>=512)+268;
        ulong d=ulong(sqrt(float(mean)));while((d+1)*(d+1)<=mean)d++;while(d*d>mean)d--;den=d;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    F rem=F(0);for(uint i=j;i<1024;i+=128){F e=eq_index(hidden_point,10,i);
        division[i/128*135+i%128]=e;if(i%128==0)division[i/128*135+128]=word(uint(den));
        rem=field_add(rem,signed_long(e,long(x[i])*weights[i]-long(den)*y[i]));
        work[i]={signed_scale(word(1),x[i]),signed_scale(e,weights[i])};}
    reduce(part,{rem,F(0)},j);
    if(!j){out[1]=part[0].zero;ulong s[25]={};for(uint i=0;i<4;i++)s[i]=parent[i];s[4]=0x6d726f6e2d64696dul;
        for(uint i=0;i<2;i++){s[5+i]=as_type<ulong2>(row[89])[i];s[7+i]=as_type<ulong2>(row[0])[i];
            s[9+i]=as_type<ulong2>(out[0])[i];s[11+i]=as_type<ulong2>(out[1])[i];}
        head_hash(s,13);for(uint i=0;i<4;i++)digest[i]=s[i];a=key_mix(digest,0);b=key_mix(digest,1);}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(uint i=j;i<1024;i+=128)work[i].quadratic=field_add(work[i].zero,field_add(times(a,work[i].quadratic),times(b,skip_basis[i])));
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    pair_sumcheck(work,1024,digest,(device Pair*)(out+2),out+23,part,point,j);
    if(!j)out[22]=work[0].zero;
}

// Bind every projection before batching its claims on the same normalized tensor.
kernel void input_seed(device const F *rows,device ulong *digest,device F *mix,constant uint2 &cfg,
    uint j [[thread_index_in_threadgroup]]){
    if(!j){
        ulong s[25]={};s[0]=0x657375662d766b71ul;uint at=1,r=ctz(cfg.x);
        for(uint h=0;h<16;h++){
            device const F *row=rows+h*cfg.y;device const ulong *d=(device const ulong*)(row+5);
            for(uint k=0;k<6;k++){s[at++]^=k<4?d[k]:as_type<ulong2>(row[259+20*r])[k-4];
                if(at==17){permutation(s);at=0;}}
        }
        head_hash(s,at);for(uint k=0;k<4;k++)digest[k]=s[k];
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(j<48)mix[j]=key_mix(digest,j);
}
kernel void input_basis(device const F *rows,device F *basis,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint width=cfg.x+1024,h=i/width/3,side=(i/width)%3,j=i%width,r=ctz(cfg.x);if(h>=16)return;
    device const F *row=rows+h*cfg.y;
    F v;
    if(j<cfg.x){
        v=side==0?word(j==cfg.z):eq_index(row+(side==1?231+19*r:7+2*r),r,j);
        v=times(v,basis[3*h+side]);
    }else v=eq_index(row+260+20*r+(side==2?0:side+1)*10,10,j-cfg.x);
    basis[48+i]=v;
}
kernel void input_pairs(device const int *normalized,device const F *basis,device F *x,device F *y,
    constant uint2 &cfg,uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint t=group/8,c=(group%8)*128+lane,width=cfg.x+1024;threadgroup F w[48];
    if(lane<48)w[lane]=basis[48+lane*width+t];threadgroup_barrier(mem_flags::mem_threadgroup);
    F sum=F(0);for(uint i=0;i<48;i++)sum=field_add(sum,times(w[i],basis[48+i*width+cfg.x+c]));
    x[t*1024+c]=t<=cfg.y?signed_scale(word(1),normalized[t*1024+c]):F(0);y[t*1024+c]=sum;
}
kernel void input_result(device const F *messages,device const F *x,device F *out,constant uint &rounds,uint j [[thread_index_in_threadgroup]]){
    if(j<3*rounds)out[j]=messages[j];if(!j)out[3*rounds]=x[0];
}

kernel void input_division(device F *work,device F *out,device ulong *digest,device const F *value,
    constant uint2 &shape,uint j [[thread_index_in_threadgroup]]){
    uint time=shape.x,r=ctz(time);threadgroup Quartic sums[128];threadgroup F point,m[3];
    if(!j){key_bind(digest,0x746174732d706e69ul,value,1);for(uint k=0;k<3;k++)m[k]=key_mix(digest,k);}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    key_rounds<9>(work,time,out,out+3*r+7,digest,sums,point,m[0],m[1],m[2],j,shape.y);
    if(j<7)out[3*r+j]=work[1+j];
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(!j){key_bind(digest,0x7365726175717369ul,out+3*r,7);out[4*r+7]=key_mix(digest,0);out[4*r+8]=key_mix(digest,1);}
}
// Sum x * (eq(time) * (a*x + norm weight) + b*skip weight).
kernel void input_squares(device const int *raw,device const int *weights,device const F *coords,
    device const F *stats,device const F *mid,device const F *skip_time,device Quartic *work,constant uint4 &cfg,uint i [[thread_position_in_grid]]){
    uint r=ctz(cfg.y),t=i/cfg.w,c=i%cfg.w;
    F x=t<=cfg.x?signed_scale(word(1),raw[i]):F(0);
    F y=field_add(times(stats[4*r+7],x),signed_scale(eq_index(coords+r,ctz(cfg.w),c),weights[c]));
    work[i]={x,eq_index(stats+3*r+7,r,t),y,cfg.z==2?F(0):times(times(stats[4*r+8],eq_index(mid,ctz(cfg.w),c)),cfg.z?eq_index(skip_time,r,t):word(t==cfg.x))};
}
inline Quartic square_coefficients(Quartic z,Quartic v){
    F dx=field_sub(v.a,z.a),de=field_sub(v.b,z.b),dy=field_sub(v.c,z.c);
    F p0=field_add(times(z.b,z.c),z.d),p2=times(de,dy),p1=field_add(field_add(times(de,z.c),times(z.b,dy)),field_sub(v.d,z.d));
    return {times(z.a,p0),field_add(times(z.a,p2),times(dx,p1)),times(dx,p2),F(0)};
}
kernel void input_square_terms(device const Quartic *work,device Quartic *parts,constant uint &pairs,
    uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    Quartic sum={};for(uint i=g*512+j;i<min((g+1)*512,pairs);i+=128){
        sum=plus4(sum,square_coefficients(work[i],work[i+pairs]));
    }
    threadgroup Quartic tmp[128];sum4(tmp,sum,j);if(!j)parts[g]=tmp[0];
}
kernel void input_square_fold(device Quartic *work,device const F *point,device F *result,
    constant uint &pairs,uint i [[thread_position_in_grid]]){
    if(i>=pairs)return;Quartic a=work[i],b=work[i+pairs];F r=*point;
    work[i]={fold(a.a,b.a,r),fold(a.b,b.b,r),fold(a.c,b.c,r),fold(a.d,b.d,r)};
    if(pairs==1)*result=work[0].a;
}

// Contract the residual and Q14 rounding remainder at the incoming time/channel point.
kernel void residual_rows(device const int *mid,device const int *rem,device const F *time,
    device const F *channel,device Pair *rows,constant uint &live,uint t [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    threadgroup Pair tmp[128];Pair v={};
    for(uint c=j;c<1024;c+=128){uint i=t*1024+c;v=combine(v,{signed_scale(channel[c],mid[i]),signed_scale(channel[c],rem[i])});}
    reduce(tmp,v,j);if(!j)rows[t]={times(time[t],tmp[0].zero),times(time[t],tmp[0].quadratic)};
}
kernel void residual_projection_seed(device const Pair *rows,device ulong *digest,device const F *incoming,
    device F *out,device F *a,device F *b,constant uint &live,uint j [[thread_index_in_threadgroup]]){
    threadgroup Pair tmp[128];Pair sum={};for(uint t=j;t<live;t+=128)sum=combine(sum,rows[t]);reduce(tmp,sum,j);
    if(!j){out[0]=tmp[0].zero;out[1]=tmp[0].quadratic;
        ulong s[25]={};for(uint k=0;k<4;k++)s[k]=digest[k];s[4]=0x6e776f6476657270ul;
        for(uint k=0;k<2;k++){s[5+k]=as_type<ulong2>(*incoming)[k];s[7+k]=as_type<ulong2>(out[0])[k];s[9+k]=as_type<ulong2>(out[1])[k];}
        head_hash(s,11);for(uint k=0;k<4;k++)digest[k]=s[k];}
    for(uint c=3072+j;c<4096;c+=128){a[c]=F(0);b[c]=F(0);}
}

// Fold only the two private factors. The verifier knows the equality point and
// checks each quadratic at that coordinate before deriving the next challenge.
inline int3 block_gate_row(device const int *g,device const int *u,device const int *rounded,
    device const int *lut,uint i,uint live){
    uint t=i/4096,c=i%4096;if(t>=live||c>=3072)return int3(0);
    uint k=t*3072+c;int a=silu_value(g[k],lut),b=u[k];
    return int3(a,b,int(long(a)*b-long(rounded[k])*16384));
}
kernel void block_gate_terms(device const int *g,device const int *u,device const int *rounded,device const int *lut,
    device const Pair *work,device const F *te,device const F *ce,device const F *original,device Quartic *parts,
    constant uint4 &cfg,uint gid [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    Quartic v={};for(uint i=gid*512+j;i<min((gid+1)*512,cfg.x);i+=128){
        F weight=times(te[i/cfg.z],ce[i%cfg.z]);Pair a,b;
        if(cfg.w){int3 x=block_gate_row(g,u,rounded,lut,i,cfg.y),y=block_gate_row(g,u,rounded,lut,i+cfg.x,cfg.y);
            a={signed_scale(word(1),x.x),signed_scale(word(1),x.y)};b={signed_scale(word(1),y.x),signed_scale(word(1),y.y)};
            v.d=field_add(v.d,times(weight,fold(signed_scale(word(1),x.z),signed_scale(word(1),y.z),*original)));
        }else{a=work[i];b=work[i+cfg.x];}
        F dx=field_sub(b.zero,a.zero),dy=field_sub(b.quadratic,a.quadratic);
        v.a=field_add(v.a,times(weight,times(a.zero,a.quadratic)));
        v.b=field_add(v.b,times(weight,field_add(times(dx,a.quadratic),times(a.zero,dy))));
        v.c=field_add(v.c,times(weight,times(dx,dy)));
    }
    threadgroup Quartic tmp[128];sum4(tmp,v,j);if(!j)parts[gid]=tmp[0];
}
kernel void block_gate_seed(device const Quartic *parts,device F *out,device ulong *digest,constant uint &groups,uint j [[thread_index_in_threadgroup]]){
    F v=F(0);for(uint i=j;i<groups;i+=128)v=field_add(v,parts[i].d);
    threadgroup Pair tmp[128];reduce(tmp,{v,F(0)},j);
    if(!j){out[1]=tmp[0].zero;key_bind(digest,0x6574616776657270ul,out,2);}
}
kernel void block_gate_fold(device const int *g,device const int *u,device const int *rounded,device const int *lut,
    device Pair *work,device const F *point,device Pair *leaf,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.x)return;Pair a,b;
    if(cfg.z){int3 x=block_gate_row(g,u,rounded,lut,i,cfg.y),y=block_gate_row(g,u,rounded,lut,i+cfg.x,cfg.y);
        a={signed_scale(word(1),x.x),signed_scale(word(1),x.y)};b={signed_scale(word(1),y.x),signed_scale(word(1),y.y)};
    }else{a=work[i];b=work[i+cfg.x];}
    work[i]={fold(a.zero,b.zero,*point),fold(a.quadratic,b.quadratic,*point)};
    if(cfg.x==1)*leaf=work[0];
}

kernel void mlp_projection_rows(device const int *gate,device const short2 *rem,device const F *time,
    device const F *channel,device Quartic *parts,constant uint &live,uint gid [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint t=gid/24,c=(gid%24)*128+j,i=t*3072+c;F w=times(time[t],channel[c]);short2 r=rem[i];
    threadgroup Quartic tmp[128];sum4(tmp,{signed_scale(w,gate[i]),signed_scale(w,r.x),signed_scale(w,r.y),F(0)},j);
    if(!j)parts[gid]=tmp[0];
}
kernel void mlp_projection_bind(device const Quartic *parts,device F *out,device ulong *digest,
    constant uint &groups,uint j [[thread_index_in_threadgroup]]){
    Quartic sum={};for(uint i=j;i<groups;i+=128)sum=plus4(sum,parts[i]);threadgroup Quartic tmp[128];sum4(tmp,sum,j);
    if(!j){out[2]=tmp[0].a;out[3]=tmp[0].b;out[4]=tmp[0].c;key_bind(digest,0x6c61756476657270ul,out,5);out[5]=key_mix(digest,0);}
}
kernel void mlp_projection_weights(device const F *gate,device const F *up,device const F *mix,
    device F *out,constant uint &unused,uint i [[thread_position_in_grid]]){out[i]=field_add(gate[i],times(*mix,up[i]));}

kernel void join_point(device const F *t,device const F *ch,device F *out,constant uint &time_bits,uint j [[thread_index_in_threadgroup]]){
    if(j<time_bits+10)out[j]=j<time_bits?t[j]:ch[j-time_bits];
}

kernel void causal_division_rows(device const long *num,device const long2 *mass,device const int *output,
    device const F *time,device const F *channel,device F *work,constant uint2 &cfg,
    uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint q=g/16,h=g%16;bool live=q<cfg.x;ulong m=live?mass[g].x:0;F w=eq_index(channel+4,7,j);
    long a=live?num[g*128+j]:0;int y=live?output[g*128+j]:0;
    threadgroup Pair parts[128];reduce(parts,{signed_long(w,a),signed_scale(w,y)},j);
    if(!j){F mf=as_type<F>(ulong2(m,0));device F *z=work+5*g;
        z[0]=times(eq_index(time,ctz(cfg.y),q),eq_index(channel,4,h));z[1]=live?inverse_word(m):F(0);z[2]=mf;
        z[3]=parts[0].zero;z[4]=field_sub(z[3],times(mf,parts[0].quadratic));}
}
kernel void causal_division(device F *work,device F *record,device ulong *digest,constant uint &time,uint j [[thread_index_in_threadgroup]]){
    uint d=ctz(time)+4;device F *out=record+1;threadgroup F mix,point;threadgroup Quartic part[128];
    if(!j){key_bind(digest,0x7669642d74746170ul,record,1);mix=key_mix(digest,0);}
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    key_rounds<5>(work,16*time,out,out+3*d,digest,part,point,mix,F(0),F(0),j);
    if(j<4)out[4*d+j]=work[1+j];threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(!j){key_bind(digest,0x6d75732d74746170ul,out+4*d,4);out[4*d+4]=key_mix(digest,0);}
}
kernel void causal_pv_rows(device const uint *gaps,device const uint *table,device const int *values,
    device const F *time,device const F *channel,device const F *stats,device F *work,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=16*cfg.y)return;uint t=i%cfg.y,h=i/cfg.y,d=ctz(cfg.y)+4;F p=F(0),v=F(0);
    for(uint q=t;q<cfg.x;q++){uint addr=(gaps[(8*q+h)*(q+1)+t]+32)/64;if(addr<4096)p=field_add(p,scale_word(time[q],table[addr]));}
    if(t<cfg.x)for(uint c=0;c<128;c++)v=field_add(v,signed_scale(channel[c],values[(t*8+h/2)*128+c]));
    device F *z=work+3*i;z[0]=eq_index(stats+3*d+d-4,4,h);z[1]=p;z[2]=field_add(v,stats[4*d+4]);
}
kernel void causal_pv_sum(device F *work,device F *record,device ulong *digest,constant uint &time,uint j [[thread_index_in_threadgroup]]){
    uint d=ctz(time)+4;device F *out=record+4*d+5;threadgroup Quartic part[128];threadgroup F point;
    key_rounds<3>(work,16*time,out,out+3*d,digest,part,point,F(0),F(0),F(0),j);
    if(!j){out[4*d]=work[1];out[4*d+1]=field_sub(work[2],record[4*d+4]);}
}

kernel void value_channel(device const F *head,device const F *c,device F *basis,constant uint &unused,uint i [[thread_position_in_grid]]){
    basis[i]=times(eq_index(head,3,i/128),eq_index(c,7,i%128));
}
kernel void value_projection_seed(device const F *basis,device const F *rem,device F *out,device ulong *digest,
    constant uint &unused,uint j [[thread_index_in_threadgroup]]){
    F r=F(0);for(uint c=j;c<1024;c+=128)r=field_add(r,times(basis[c],rem[c]));
    threadgroup Pair tmp[128];reduce(tmp,{r,F(0)},j);
    if(!j){out[2]=tmp[0].zero;key_bind(digest,0x6a72707674746170ul,out,3);}
}

// Each shard sums four 32-bit limbs independently. A companion counter records
// each carry, so atomic update order cannot affect the field element.
constant uint exp_shards=16,exp_bucket_count=4097;
kernel void exp_hist_clear(device uint *bins,constant uint &n,uint i [[thread_position_in_grid]]){if(i<n)bins[i]=0;}
inline void histogram_add(device atomic_uint *bins,uint bucket,F w){
        for(uint limb=0;limb<4;limb++){
            uint x=w[limb],old=atomic_fetch_add_explicit(bins+bucket+limb,x,memory_order_relaxed);
            if(old>~x)atomic_fetch_add_explicit(bins+bucket+4+limb,1u,memory_order_relaxed);
        }
}
kernel void causal_exp_hist(device const uint *gaps,device const long2 *mass,device const F *qe,device const F *he,
    device const F *ke,device atomic_uint *bins,device Quartic *rows,constant uint &live,
    uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint q=g/16,h=g%16;F base=times(qe[q],he[h]);int maximum=int(mass[g].y);Quartic v={};
    for(uint k=j;k<=q;k+=128){
        uint gap=gaps[(8*q+h)*(q+1)+k],addr=min((gap+32)/64,4096u);uint2 b=gap_bounds(addr);
        F w=times(base,ke[k]);uint bucket=((g+k)%exp_shards*exp_bucket_count+addr)*8;
        histogram_add(bins,bucket,w);
        v=plus4(v,{signed_scale(w,maximum),signed_scale(w,maximum-int(gap)),scale_word(w,gap-b.x),scale_word(w,b.y-gap)});
    }
    threadgroup Quartic tmp[128];sum4(tmp,v,j);if(!j)rows[g]=tmp[0];
}
kernel void causal_exp_bind(device const Quartic *rows,device F *record,device ulong *digest,constant uint &count,uint j [[thread_index_in_threadgroup]]){
    Quartic v={};for(uint i=j;i<count;i+=128)v=plus4(v,rows[i]);threadgroup Quartic tmp[128];sum4(tmp,v,j);
    if(!j){*(device Quartic*)(record+1)=tmp[0];key_bind(digest,0x7078652d74746170ul,record,5);for(uint k=0;k<3;k++)record[5+k]=key_mix(digest,k);}
}
inline F histogram_value(device const uint *bins,uint stride,uint i){
    F w=F(0);
        for(uint j=0;j<exp_shards;j++){device const uint4 *p=(device const uint4*)(bins+8*(j*stride+i));
            uint4 hi=p[1];F carry=field_add(F(0,hi.x,hi.y,hi.z),as_type<F>(ulong2(ulong(hi.w)*delta,0)));
            w=field_add(w,field_add(field_add(p[0],F(0)),carry));}
    return w;
}
kernel void causal_exp_pairs(device const uint *bins,device const uint *lut,device const F *mix,device F *a,device F *b,
    constant uint &unused,uint i [[thread_position_in_grid]]){
    F w=F(0),v=F(0);if(i<exp_bucket_count){
        w=histogram_value(bins,exp_bucket_count,i);
        uint2 r=gap_bounds(i);v=field_add(field_add(scale_word(mix[0],r.x),scale_word(mix[1],r.y-r.x)),field_add(mix[2],i<4096?word(lut[i]):F(0)));
    }a[i]=w;b[i]=v;
}

kernel void causal_qk_remainders(device const short2 *rem,device const F *q,device const F *k,device const F *head,
    device Pair *out,constant uint &live,uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint t=g/16,h=g%16; F w=times(q[t],head[h]);Pair v={};
    for(uint i=j;i<=t;i+=128){F e=times(w,k[i]);short2 r=rem[(8*t+h)*(t+1)+i];v=combine(v,{signed_scale(e,r.x),signed_scale(e,r.y)});}
    threadgroup Pair p[128];reduce(p,v,j);if(!j)out[g]=p[0];
}
kernel void causal_qk_seed(device const Pair *parts,device F *out,device ulong *digest,device F *mix,constant uint &n,uint j [[thread_index_in_threadgroup]]){
    Pair v={};for(uint i=j;i<n;i+=128)v=combine(v,parts[i]);threadgroup Pair p[128];reduce(p,v,j);
    if(!j){out[1]=p[0].zero;out[2]=p[0].quadratic;key_bind(digest,0x726b712d74746170ul,out,3);*mix=key_mix(digest,0);}
}
kernel void causal_qk_pairs(device const int *query,device const int *key,device const F *q,device const F *k,device const F *head,
    device F *a,device F *b,device const ulong *rows,device const F *mix,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint h=i/128,c=i%128;F prefix=F(0),hw=scale_word(head[h],1448);
    for(uint t=0;t<cfg.y;t++){uint at=t*2048+i;
        if(t<cfg.x){prefix=field_add(prefix,signed_scale(k[t],key[(t*8+h/2)*128+c]));
            a[at]=signed_scale(word(1),query[at]);b[at]=times(times(hw,q[t]),field_add(prefix,signed_scale(*mix,key[(uint(rows[t*16+h]>>48)*8+h/2)*128+c])));}
        else{a[at]=F(0);b[at]=F(0);}
    }
}
kernel void causal_qk_end(device const F *b,device F *out,device ulong *digest,constant uint &unused,uint j [[thread_index_in_threadgroup]]){
    if(!j){out[1]=b[0];key_bind(digest,0x79656b2d74746170ul,out,2);}
}
kernel void causal_key_suffix(device const F *point,device const F *q,device const F *k,device F *out,
    device const ulong *rows,device const F *mix,constant uint2 &cfg,uint h [[thread_index_in_threadgroup]]){
    if(h>=16)return;
    device F *row=out+h*cfg.y;
    for(uint t=0;t<cfg.x;t++)row[t]=F(0);
    F sum=F(0);
    for(uint t=cfg.x;t--;){
        F w=times(q[t],eq_index(point,ctz(cfg.y),t));sum=field_add(sum,w);
        uint key=uint(rows[t*16+h]>>48);row[key]=field_add(row[key],times(w,*mix));
        row[t]=field_add(row[t],times(sum,k[t]));
    }
}
kernel void causal_key_pairs(device const int *key,device const F *point,device const F *head,device const F *suffix,
    device F *a,device F *b,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint t=i/1024,h=i/128%8,c=i%128;uint d=ctz(cfg.y);if(t>=cfg.x){a[i]=F(0);b[i]=F(0);return;}
    F hw=F(0);for(uint j=2*h;j<=2*h+1;j++)hw=field_add(hw,times(suffix[j*cfg.y+t],times(head[j],eq_index(point+d,4,j))));
    a[i]=signed_scale(word(1),key[i]);b[i]=scale_word(times(hw,eq_index(point+d+4,7,c)),1448);
}

kernel void point_snapshot(device const F *p,device F *out,constant uint &n,uint i [[thread_index_in_threadgroup]]){if(i<n)out[i]=p[i];}
kernel void block_rope_pairs(device const int *x,device const int *y,device const int2 *table,device const F *p,
    device F *a,device F *b,device F *parts,constant uint4 &cfg,uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint h=g%cfg.z,t=g/cfg.z,td=ctz(cfg.y),hd=ctz(cfg.z),at=g*128+j;
    F rem=F(0),coef=F(0);int v=0;
    if(t<cfg.x){uint c=j%64,base=g*128+c;int2 cs=table[t*64+c];v=x[at];
        F row=times(eq_index(p,td,t),eq_index(p+td,hd,h));F w=times(row,eq_index(p+td+hd+1,6,c));
        F hi=p[td+hd],lo=field_sub(word(1),hi);
        coef=times(w,j<64?field_add(signed_scale(lo,cs.x),signed_scale(hi,cs.y)):field_sub(signed_scale(hi,cs.x),signed_scale(lo,cs.y)));
        long raw=j<64?long(x[base])*cs.x-long(x[base+64])*cs.y:long(x[base])*cs.y+long(x[base+64])*cs.x;
        rem=signed_long(times(w,j<64?lo:hi),raw-long(y[at])*16384);
    }
    a[at]=signed_scale(word(1),v);b[at]=coef;threadgroup Pair tmp[128];reduce(tmp,{rem,F(0)},j);if(!j)parts[g]=tmp[0].zero;
}
kernel void block_rope_seed(device const F *parts,device const F *value,device F *out,device ulong *digest,constant uint &n,uint j [[thread_index_in_threadgroup]]){
    F sum=F(0);for(uint i=j;i<n;i+=128)sum=field_add(sum,parts[i]);threadgroup Pair tmp[128];reduce(tmp,{sum,F(0)},j);
    if(!j){F v=*value;out[1]=tmp[0].zero;
        ulong s[25]={};for(uint i=0;i<4;i++)s[i]=digest[i];s[4]=0x65706f7276657270ul;
        for(uint i=0;i<2;i++){s[5+i]=as_type<ulong2>(v)[i];s[7+i]=as_type<ulong2>(out[1])[i];}
        head_hash(s,9);for(uint i=0;i<4;i++)digest[i]=s[i];}
}

kernel void qkv_remainders(device const int *rem,device const F *time,device const F *channels,device F *out,
    constant uint &width,uint t [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    F s=F(0);for(uint c=j;c<width;c+=128)s=field_add(s,signed_scale(channels[c],rem[t*width+c]));
    threadgroup Pair tmp[128];reduce(tmp,{s,F(0)},j);if(!j)out[t]=times(time[t],tmp[0].zero);
}
kernel void qkv_seed(device const F *qr,device const F *kr,device const F *q,device const F *k,device const F *v,
    device F *out,device ulong *digest,constant uint &live,uint j [[thread_index_in_threadgroup]]){
    Pair s={};for(uint t=j;t<live;t+=128)s=combine(s,{qr[t],kr[t]});threadgroup Pair tmp[128];reduce(tmp,s,j);
    if(!j){out[0]=*q;out[1]=*k;out[2]=*v;out[3]=tmp[0].zero;out[4]=tmp[0].quadratic;key_bind(digest,0x7475706e69766b71ul,out,5);out[5]=key_mix(digest,0);out[6]=key_mix(digest,1);}
}
kernel void qkv_pairs(device const int *x,device const F *times_basis,device const F *channels,
    device const F *mix,device F *a,device F *b,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint t=i/1024,c=i%1024;a[i]=t<cfg.x?signed_scale(word(1),x[i]):F(0);
    F w=times(times_basis[t],channels[c]);for(uint s=1;s<3;s++)w=field_add(w,times(times(mix[s-1],times_basis[s*cfg.y+t]),channels[s*1024+c]));b[i]=w;
}

kernel void block_silu_hist(device const int *gate,device const int *lut,device const F *te,device const F *ce,
    device atomic_uint *bins,device Quartic *parts,constant uint &unused,uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint i=g*128+j,t=i/3072,c=i%3072;int x=gate[i];uint key=silu_key(x);F w=times(te[t],ce[c]);
    histogram_add(bins,8*((g%exp_shards)*8195+key),w);
    uint4 v=silu_slacks(x,key,silu_interval(key,lut));threadgroup Quartic tmp[128];
    sum4(tmp,{scale_word(w,v.x),scale_word(w,v.y),scale_word(w,v.z),scale_word(w,v.w)},j);
    if(!j)parts[g]=tmp[0];
}
kernel void block_silu_bind(device const Quartic *parts,device F *out,device ulong *digest,
    constant uint &n,uint j [[thread_index_in_threadgroup]]){
    Quartic v={};for(uint i=j;i<n;i+=128)v=plus4(v,parts[i]);threadgroup Quartic tmp[128];sum4(tmp,v,j);
    if(!j){*(device Quartic*)out=tmp[0];key_bind(digest,0x31756c69736b6c62ul,out,4);for(uint k=0;k<4;k++)out[4+k]=key_mix(digest,k);}
}
kernel void block_silu_pairs(device const uint *bins,device const int *lut,device const F *mix,device F *a,device F *b,
    constant uint &unused,uint i [[thread_position_in_grid]]){
    int4 c=silu_interval(i,lut);F v=F(0);for(uint k=0;k<4;k++)v=field_add(v,signed_scale(mix[k],c[k]));
    a[i]=i<8195?histogram_value(bins,8195,i):F(0);b[i]=v;
}

// Fold the four address nibbles directly from the gate on the first round.
// Equality on the token/channel point factors into the bound prefix and two suffix tables.
kernel void address_basis(device const F *table_point,device const F *hist,device ulong *chain,device F *lut,
    constant uint &exp_bits,uint j [[thread_index_in_threadgroup]]){
    uint depth=exp_bits?13:14;
    if(!j){key_bind(chain,exp_bits?0x3172646461707865ul:0x31726464616b6c62ul,hist,1);lut[64]=word(1);}
    if(j<64){uint n=j/16,bits=min(4u,depth-4*n);lut[j]=(j%16)<(1u<<bits)?eq_index(table_point+depth-min(depth,4*n+4),bits,j%16):F(0);}
}
inline Quartic address_row(device const int *gate,device const F *lut,uint i,uint live){
    uint t=i/4096,c=i%4096;if(t>=live||c>=3072)return {};
    uint a=silu_key(gate[t*3072+c]);return {lut[a&15],lut[16+((a>>4)&15)],lut[32+((a>>8)&15)],lut[48+(a>>12)]};
}
inline void address_product(F a,F b,F c,F d,thread F (&p)[3]){
    p[0]=times(a,c);p[2]=times(field_sub(b,a),field_sub(d,c));p[1]=field_sub(field_sub(times(b,d),p[0]),p[2]);
}
kernel void address_terms(device const int *gate,device const F *lut,device const Quartic *work,
    device const F *te,device const F *ce,device F *parts,constant uint4 &cfg,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F s[5]={};
    for(uint i=group*512+lane;i<min(group*512+512,cfg.x);i+=128){
        Quartic a,b;if(cfg.w){a=address_row(gate,lut,i,cfg.y);b=address_row(gate,lut,i+cfg.x,cfg.y);}
        else{a=work[i];b=work[i+cfg.x];}
        F w=times(te[i/cfg.z],ce[i%cfg.z]),p[3],q[3];address_product(a.a,b.a,a.b,b.b,p);address_product(a.c,b.c,a.d,b.d,q);
        for(uint k=0;k<3;k++)p[k]=times(p[k],w);
        for(uint k=0;k<3;k++)for(uint n=0;n<3;n++)s[k+n]=field_add(s[k+n],times(p[k],q[n]));
    }
    threadgroup Quartic tmp[128];threadgroup Pair last[128];sum4(tmp,{s[0],s[1],s[2],s[3]},lane);reduce(last,{s[4],F(0)},lane);
    if(!lane){*(device Quartic*)(parts+5*group)=tmp[0];parts[5*group+4]=last[0].zero;}
}
kernel void address_challenge(device const F *parts,device const F *anchor,device F *lut,device ulong *chain,device F *message,device F *point,
    constant uint &groups,uint j [[thread_index_in_threadgroup]]){
    Quartic s={};F last=F(0);for(uint g=j;g<groups;g+=128){s=plus4(s,*(device const Quartic*)(parts+5*g));last=field_add(last,parts[5*g+4]);}
    threadgroup Quartic tmp[128];threadgroup Pair end[128];sum4(tmp,s,j);reduce(end,{last,F(0)},j);
    if(!j){
        F p[6]={tmp[0].a,tmp[0].b,tmp[0].c,tmp[0].d,end[0].zero,F(0)};
        F lo=field_sub(word(1),*anchor),hi=field_sub(*anchor,lo),prefix=lut[64];
        for(uint n=0;n<5;n++){uint k=n?1+n:0;message[n]=times(prefix,field_add(times(lo,p[k]),k?times(hi,p[k-1]):F(0)));}
        ulong state[25]={};for(uint k=0;k<4;k++)state[k]=chain[k];for(uint k=0;k<10;k++)state[4+k]=((device const ulong*)message)[k];
        head_hash(state,14);for(uint k=0;k<4;k++)chain[k]=state[k];F x=field_add(as_type<F>(ulong2(state[0],state[1])),F(0));
        *point=x;lut[64]=times(prefix,fold(lo,*anchor,x));
    }
}
kernel void address_fold(device const int *gate,device const F *lut,device Quartic *work,device const F *point,device F *leaf,device ulong *chain,
    constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.x)return;Quartic a,b;if(cfg.z){a=address_row(gate,lut,i,cfg.y);b=address_row(gate,lut,i+cfg.x,cfg.y);}
    else{a=work[i];b=work[i+cfg.x];}
    Quartic v={fold(a.a,b.a,*point),fold(a.b,b.b,*point),fold(a.c,b.c,*point),fold(a.d,b.d,*point)};work[i]=v;
    if(cfg.x==1){*(device Quartic*)leaf=v;key_bind(chain,0x316661656c726461ul,leaf,4);}
}

// Scalar weights for the recursive linear relation at the public row challenge.
// The opening uses a 64-coefficient evaluation ring even on the degree-128 side.
kernel void recursive_linear(device const uint *map,device const F *s,device const F *keys,device const char *coins,
    device const F *query,device const F *columns,device const F *blocks,device F *out,
    constant uint4 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.w)return;uint d=cfg.x,c=d==64?512:256,r=d==64?6:3,b=d==64?92:30,ns=d==64?2:1,
        depth=d==64?43:22,bits=d==64?3:6,fd=d==64?4:2,pack=d/64,br=1+r,er=br+ns,fr=er+pack;
    uint lo=0,hi=cfg.y;while(lo+1<hi){uint m=(lo+hi)/2;if(map[6*m+5]<=i)lo=m;else hi=m;}
    device const uint *sp=map+6*lo;uint kind=sp[1],src=sp[2],n=sp[3],ring=sp[4],j=i-sp[5],k=j%ring,h=j/ring%depth;
    device const F *beta=s+513,*powers=s+529;F w=F(0),g=powers[h*(bits/3)];
    uint outer=r*b*depth/ns,eval=b*depth;
    uint aoff=0,boff=r*c,eoff=boff+outer,foff=eoff+pack*eval,goff=foff+512;
    if(kind==1){
        uint lane=j%d,col=j/d/fd%c;F ak=F(0);for(uint v=0;v<r;v++)ak=field_add(ak,times(beta[1+v],keys[aoff+v*c+col]));
        F opening=times(beta[0],times(columns[col],s[lane/pack]));
        if(pack==2)opening=times(opening,(lane&1)?query[0]:field_sub(word(1),query[0]));
        w=field_sub(F(0),times(powers[(j/d%fd)*(bits/3)],field_add(opening,times(ak,s[lane]))));
    }else if(kind==2||kind==3){
        bool inner=kind==3;uint nr=inner?r:1,block=(src+j/(ring*depth)*ring)/(nr*ring),rank=j/(ring*depth)%nr;
        uint slot=((block%(inner?b/ns:b))*nr+rank)*depth+h;
        F matrix=F(0);if(inner)matrix=times(beta[br+block/(b/ns)],keys[boff+slot]);
        else for(uint side=0;side<pack;side++)matrix=field_add(matrix,times(beta[er+side],keys[eoff+side*eval+slot]));
        F coin=keys[goff+256+(inner?b:0)+block];
        F v=times(s[k],times(coin,beta[inner?1+rank:0]));
        if(!inner)v=field_add(v,times(beta[fr+4],blocks[block*64+k]));
        w=field_add(times(matrix,s[k]),times(g,v));
    }else if(kind>=4&&kind<=6){
        uint row;if(kind==4)row=src?1+j/(depth*ring):0;
        else if(src==0)row=(kind==5?br:er)+j/(depth*ring);
        else row=fr+(ring==16?2:0)+(kind==6);
        w=field_sub(F(0),times(beta[row],times(g,times(s[k],field_add(word(1),s[ring])))));
    }else if(kind>=7){
        bool root=kind==7,first=n>32;uint next=first?32:16,prior=first?(root?d:64):32,off=j%n;
        uint from=first?(root?br:er)+off/prior:fr+!root,to=fr+2*!first+!root;
        F power=F(0);power[(j/n)/32]=1u<<((j/n)%32);
        w=field_sub(times(beta[to],times(keys[(first?foff:goff)+j/next],s[j%next])),times(beta[from],times(power,s[off%prior])));
    }
    out[i]=w;
}
kernel void recursive_coin_values(device const char *coins,device const F *s,device F *out,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=2*cfg.y)return;F v=F(0);uint stride=i<cfg.y?1:cfg.x/64;
    for(uint k=0;k<64;k++)v=field_add(v,signed_scale(s[stride*k],coins[(i%cfg.y)*64+k]));out[i]=v;
}

// Evaluation at alpha of X^k times a public ring polynomial modulo X^d+1.
kernel void reduced_rotations(device const F *matrix,device const char *coins,device const F *p,device F *out,
                              constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.y)return;
    uint d=cfg.x;F v={};
    for(uint j=0;j<d;j++) v=field_add(v,cfg.z?signed_scale(p[j],coins[i*d+j]):times(p[j],matrix[i*d+j]));
    F wrap=field_add(word(1),p[d]);
    for(uint k=0;k<d;k++){
        out[i*d+k]=v;uint j=(i+1)*d-1-k;
        v=field_sub(times(p[1],v),cfg.z?signed_scale(wrap,coins[j]):times(wrap,matrix[j]));
    }
}

kernel void reduced_linear(device const uint *spans,device const F *p,device const F *key,device const F *eq,
                           device F *out,device const F *eta,constant uint *cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg[3])return;
    uint blocks=cfg[0],ranks=cfg[1],outer=cfg[2],depth=cfg[4],fold=cfg[5];
    uint cols=cfg[8],compressed=cols==1024;uint br=1+ranks,er=br+outer,fr=er+1,large=max(cols*ranks,outer*ranks*blocks*depth)*64;
    device const F *beta=eq+cols+64*(1u<<(32-clz(blocks-1))), *g=p+529,*coins=key+large+(compressed?512*32+256*16:0);
    uint seg=0;while(seg<(compressed?6:2)&&spans[(seg+1)*6+5]<=i)seg++;
    uint j=i-spans[seg*6+5],k=j%64;
    if(seg==0){
        uint col=j/64/fold;F w=times(beta[0],times(eq[col],p[k]));
        for(uint r=0;r<ranks;r++)w=field_add(w,times(beta[1+r],key[(r*cols+col)*64+k]));
        uint h=j/64%fold;F v=field_sub(F(0),w);
        if(cfg[6]){device const F *low=beta+cfg[7];uint z=col*64+k;v=field_add(v,times(*eta,times(low[z%256],low[256+z/256])));}
        out[i]=times(g[h],v);return;
    }
    if(seg<=2){
        bool inner=seg==2;uint r=inner?(j/64/depth)%ranks:0,b=j/64/depth/(inner?ranks:1);
        uint h=j/64%depth,slot=j/64; F w=times(beta[inner?1+r:0],coins[b*64+k]);
        if(!inner)w=field_add(w,times(beta[fr+4*compressed],eq[cols+b*64+k]));
        F v=times(beta[inner?br:er],key[slot*64+k]);
        if(inner&&outer==2)v=field_add(v,times(beta[br+1],key[(slot+blocks*ranks*depth)*64+k]));
        out[i]=field_add(v,times(g[h],w));return;
    }
    bool root=seg==3||seg==5,first=seg<5;uint n=spans[seg*6+3],off=j%n,bit=j/n;
    uint from=first?(root?br+off/64:er):fr+!root,to=fr+2*!first+!root;
    F pow2={};pow2[bit/32]=1u<<(bit%32);
    out[i]=field_sub(times(beta[to],key[large+(first?0:512*32)+j]),
                     times(beta[from],times(pow2,p[off%(first?64:32)])));
}

kernel void response_norm(device const int *response,device atomic_uint *failure,
                          device F *squared,constant uint2 &size,uint lane [[thread_index_in_threadgroup]]){
    ulong sum=0;
    for(uint i=lane;i<size.x;i+=128){long x=response[i];sum+=ulong(x*x);}
    threadgroup ulong parts[128];parts[lane]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n/=2){if(lane<n)parts[lane]+=parts[lane+n];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane){*squared=as_type<F>(ulong2(parts[0],0));if(parts[0]>size.y)atomic_store_explicit(failure,1u,memory_order_relaxed);}
}

// The physical response occupies the low addresses, padded with zero to the
// digit domain. Fold its MLE together with the equality and digit image.
struct PhysicalRow {F eq,image,z;};
kernel void physical_rows(device const char *w,device const int *z,device const F *basis,device PhysicalRow *out,device F *norm,
                      constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint lo=1u<<(cfg.x/2),hi=1u<<(cfg.x-cfg.x/2);if(i>=lo*hi)return;
    if(!i)*norm=*(device const F*)(z+cfg.z);
    out[i]={times(basis[hi+i/lo],basis[2*hi+lo+i%lo]),word(digit_image(w,i,cfg.y)),signed_scale(word(1),i<cfg.z?z[i]:0)};
}
kernel void physical_terms(device const PhysicalRow *rows,device const F *co,device const F *merge,device F *out,
                       constant uint &pairs,uint g [[threadgroup_position_in_grid]],uint l [[thread_index_in_threadgroup]]){
    F s[5]={};
    for(uint i=g*512+l;i<min(pairs,(g+1)*512);i+=128){
        PhysicalRow a=rows[2*i],b=rows[2*i+1];F dx=field_sub(b.image,a.image),de=field_sub(b.eq,a.eq),dz=field_sub(b.z,a.z);
        F p[5]={co[4]};for(uint j=0;j<4;j++){
            for(int k=int(j)+1;k>=0;k--)p[k]=field_add(times(p[k],a.image),k?times(p[k-1],dx):F(0));
            p[0]=field_add(p[0],co[3-j]);
        }
        s[0]=field_add(s[0],field_add(times(a.eq,p[0]),times(*merge,times(a.z,a.z))));
        for(uint k=2;k<=5;k++)s[k-1]=field_add(s[k-1],field_add(k<5?times(a.eq,p[k]):F(0),times(de,p[k-1])));
        s[1]=field_add(s[1],times(*merge,times(dz,dz)));
    }
    threadgroup Quartic q[128];threadgroup Pair t[128];sum4(q,{s[0],s[1],s[2],s[3]},l);reduce(t,{s[4],F(0)},l);
    if(!l){*(device Quartic*)(out+5*g)=q[0];out[5*g+4]=t[0].zero;}
}
kernel void physical_message(device const F *in,device F *out,constant uint &groups,uint j [[thread_index_in_threadgroup]]){
    if(j>=5)return;F s=F(0);for(uint g=0;g<groups;g++)s=field_add(s,in[5*g+j]);out[j]=s;
}
kernel void physical_fold(device const PhysicalRow *src,device PhysicalRow *dst,device const F *r,device F *end,
                      constant uint &pairs,uint i [[thread_position_in_grid]]){
    if(i>=pairs)return;PhysicalRow a=src[2*i],b=src[2*i+1];
    PhysicalRow v={fold(a.eq,b.eq,*r),fold(a.image,b.image,*r),fold(a.z,b.z,*r)};
    dst[i]=v;if(pairs==1){end[0]=v.z;end[1]=v.image;}
}

kernel void terminal_commit(device ulong *image,constant uint &unused,uint i [[thread_position_in_grid]]){
    if(i)return;device ulong *last=image+2560;
    ulong s[25]={0x63702d6174696b61ul,0x2d646c6569662f73ul,0x762f747365676964ul,0x38ul};
    uint at=4;for(uint j=0;j<512;j++){s[at++]^=last[j];if(at==17){permutation(s);at=0;}}
    head_hash(s,at);for(uint k=0;k<4;k++)last[k]=s[k];
}

// Bind 256 row-statistic words per SHA3 leaf. All selected output rows share the same tables.
kernel void row_leaves(device const ulong *squares,device ulong *leaves,constant uint &count,
                        uint i [[thread_position_in_grid]]) {
    if(i >= (count+255)/256) return;
    ulong s[25]={};uint at=0;
    for(uint k=256*i;k<min(count,256*i+256);k++){
        s[at]^=squares[k];if(++at==17){permutation(s);at=0;}
    }
    head_hash(s,at);for(uint j=0;j<4;j++)leaves[4*i+j]=s[j];
}

// Reduce the four independently queried SiLU nibbles to one PCS address point.
kernel void silu_digit_counts(device const int *gate,device const F *te,device const F *ce,
    device atomic_uint *bins,constant uint &unused,uint i [[thread_position_in_grid]]){
    uint a=silu_key(gate[i]),shard=(i/128)%256;
    F w=times(te[i/3072],ce[i%3072]);
    for(uint n=0;n<4;n++,a>>=4)histogram_add(bins,8*(64*shard+16*n+(a&15)),w);
}
kernel void silu_digit_reduce(device const uint *bins,device const F *lut,device ulong *chain,
    device F *out,device const F *channel,device F *opening,device const F *factor,constant uint &unused,uint j [[thread_index_in_threadgroup]]){
    if(!unused && j<12){opening[4+j]=channel[11-j];opening[20+j]=factor[11-j];}if(!unused && j<4)opening[16+j]=0;
    threadgroup F counts[64],weights[64],mix[4],x;
    if(j<4)mix[j]=key_mix(chain,j);
    if(j<64){
        F w=F(0);
        for(uint s=0;s<16;s++)w=field_add(w,histogram_value(bins+s*16*64*8,64,j));
        counts[j]=w;weights[j]=lut[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint rd=0;rd<4;rd++){
        uint n=8>>rd;
        if(!j){
            F c=F(0),q=F(0);
            for(uint d=0;d<4;d++){
                F cd=F(0),qd=F(0);uint k=16*d;
                for(uint i=0;i<n;i++,k++){
                    cd=field_add(cd,times(counts[k],weights[k]));
                    qd=field_add(qd,times(field_sub(counts[k+n],counts[k]),field_sub(weights[k+n],weights[k])));
                }
                c=field_add(c,times(mix[d],cd));q=field_add(q,times(mix[d],qd));
            }
            out[2*rd]=c;out[2*rd+1]=q;ulong state[25]={};
            for(uint i=0;i<4;i++)state[i]=chain[i];
            ulong2 a=as_type<ulong2>(c),b=as_type<ulong2>(q);
            state[4]=a.x;state[5]=a.y;state[6]=b.x;state[7]=b.y;
            head_hash(state,8);for(uint i=0;i<4;i++)chain[i]=state[i];
            x=field_add(as_type<F>(ulong2(state[0],state[1])),F(0));opening[3-rd]=x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(j<64 && j%16<n){counts[j]=fold(counts[j],counts[j+n],x);weights[j]=fold(weights[j],weights[j+n],x);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!j){for(uint d=0;d<4;d++)out[8+d]=counts[16*d];key_bind(chain,0x31736370756c6973ul,out+8,4);}
}
kernel void silu_capture(device const int *x,device int *gates,device atomic_uint *mask,constant uint &unused,uint i [[thread_position_in_grid]]){
    int gate=x[i];gates[i]=gate;uint key=silu_key(gate);
    uint4 slack=silu_slacks(gate,key,silu_interval(key,nullptr));uint used=0;
    for(uint c=0;c<4;c++)for(uint j=0;j<7;j++)if((slack[c]>>(4*j))&15)used|=1u<<(7*c+j);
    uint bits=simd_or(used);if((i&31)==0)atomic_fetch_or_explicit(mask,bits,memory_order_relaxed);
}
kernel void silu_columns(device const int *gates,device uchar *columns,device const uint *planes,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint col=cfg.x+i/4096,c=i%4096,mask=*planes,width=cfg.z?popcount(mask):4;
    uchar digit=16;
    if(col<width*cfg.y && c<3072){
        int x=gates[col/width*3072+c];uint key=silu_key(x),k=col%width;
        if(cfg.z){
            for(uint j=0;j<k;j++)mask&=mask-1;
            uint plane=ctz(mask);uint4 v=silu_slacks(x,key,silu_interval(key,nullptr));
            digit=(v[plane/7]>>(4*(plane%7)))&15;
        }else digit=(key>>(4*k))&15;
    }
    columns[i]=digit;
}
inline bool lookup_in_prefix(uint4 cfg,uint column,uint row){
    return cfg.y<2 || ulong((cfg.x+column)/cfg.z)*4096+row<cfg.w;
}
kernel void lookup_onehot_weights(device const F *anchor,device const F *row,device const F *query,
    device Quartic *weights,constant uint4 &cfg,uint i [[thread_position_in_grid]]){
    uint p=i/4096,c=i%4096;F q=lookup_in_prefix(cfg,p,c)?times(anchor[110+p],query[c]):F(0);
    weights[i]={times(anchor[16+p],row[c]),(cfg.y&1)?q:(cfg.x+p)%4==3?times(anchor[157+p],row[c]):F(0),times(anchor[63+p],row[c]),(cfg.y&1)?F(0):q};
}
kernel void lookup_query_values(device const uchar *cols,device const F *point,device const F *rows,device F *out,
    constant uint4 &cfg,uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    threadgroup F lut[16],s[128];if(j<16){F v=word(1);for(uint b=0;b<4;b++)v=times(v,(j>>b)&1?point[b]:field_sub(word(1),point[b]));lut[j]=v;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    F v=0;for(uint i=j;i<4096;i+=128){uint d=cols[g*4096+i];if(d<16 && lookup_in_prefix(cfg,g,i))v=field_add(v,(cfg.y&1)?scale_word(rows[i],d):times(rows[i],lut[d]));}
    s[j]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(j<n)s[j]=field_add(s[j],s[j+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}if(!j)out[g]=s[0];
}

// Fold the head bits from triangular integer gaps before materializing a field array.
inline Quartic exp_head_prefix(device const uint *gaps,device const F *lut,device const F *r,
    uint round,uint head,uint q,uint k,uint live){
    Quartic v={};if(q>=live||k>q)return v;
    for(uint p=0;p<(1u<<round);p++){
        uint h=(p<<(4-round))|head,at=(8*q+h)*(q+1)+k;
        uint key=min((gaps[at]+32)/64,4096u);F w=eq_index(r,round,p);
        v=plus4(v,{times(w,lut[key&15]),times(w,lut[16+(key>>4&15)]),
                   times(w,lut[32+(key>>8&15)]),times(w,lut[48+(key>>12)])});
    }
    return v;
}
kernel void exp_head_terms(device const uint *gaps,device const F *lut,device const F *r,device const F *anchor,
    device const F *qe,device const F *ke,device F *parts,constant uint3 &cfg,
    uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint n=cfg.x,d=cfg.z,step=8>>d,count=step*n*n;F s[5]={};
    for(uint i=g*512+j;i<min(count,512*(g+1));i+=128){
        uint h=i/(n*n),q=(i/n)%n,k=i%n;
        Quartic a=exp_head_prefix(gaps,lut,r,d,h,q,k,cfg.y);
        Quartic b=exp_head_prefix(gaps,lut,r,d,h+step,q,k,cfg.y);
        F weight=times(eq_index(anchor+d+1,3-d,h),times(qe[q],ke[k])),p[3],v[3];
        address_product(a.a,b.a,a.b,b.b,p);address_product(a.c,b.c,a.d,b.d,v);
        for(uint l=0;l<3;l++){F w=times(weight,p[l]);for(uint m=0;m<3;m++)s[l+m]=field_add(s[l+m],times(w,v[m]));}
    }
    threadgroup Quartic t[128];threadgroup Pair z[128];sum4(t,{s[0],s[1],s[2],s[3]},j);reduce(z,{s[4],F(0)},j);
    if(!j){*(device Quartic*)(parts+5*g)=t[0];parts[5*g+4]=z[0].zero;}
}
kernel void exp_head_rows(device const uint *gaps,device const F *lut,device const F *r,device Quartic *work,
    device F *leaf,device ulong *chain,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    if(i>=cfg.x*cfg.x)return;
    Quartic v=exp_head_prefix(gaps,lut,r,4,0,i/cfg.x,i%cfg.x,cfg.y);work[i]=v;
    if(cfg.x==1){*(device Quartic*)leaf=v;key_bind(chain,0x316661656c726461ul,leaf,4);}
}

kernel void exp_digit_counts(device const uint *gaps,device const F *he,device const F *qe,device const F *ke,
    device atomic_uint *bins,constant uint2 &cfg,uint i [[thread_position_in_grid]]){
    uint k=i%cfg.x,q=(i/cfg.x)%cfg.x,h=i/(cfg.x*cfg.x);
    if(h>=16||q>=cfg.y||k>q)return;
    uint a=min((gaps[(8*q+h)*(q+1)+k]+32)/64,4096u),shard=(i/128)%256;
    F w=times(he[h],times(qe[q],ke[k]));
    for(uint n=0;n<4;n++,a>>=4)histogram_add(bins,8*(64*shard+16*n+(a&15)),w);
}

kernel void attention_capture(device const int *q,device const int *k,device const ulong *dots,device int *saved,
    constant uint &live,uint i [[thread_position_in_grid]]){
    if(i>=live*3088)return;uint t=i/3088,c=i%3088;
    saved[i]=c<2048?q[2048*t+c]:c<3072?k[1024*t+c-2048]:int(nearest(nearest(as_type<long>(dots[16*t+c-3072]),16384)*1448,16384));
}
kernel void attention_gaps(device const int *saved,device uint *gaps,constant uint &live,
    uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint t=g/16,h=g%16;device const int *q=saved+t*3088+h*128;
    if(!j)gaps[g]=as_type<uint>(saved[t*3088+3072+h]);
    for(uint k=j;k<=t;k+=128){device const int *key=saved+k*3088+2048+h/2*128;long dot=0;
        for(uint c=0;c<128;c++)dot+=long(q[c])*key[c];
        long a=nearest(dot,16384),scaled=1448*a,b=nearest(scaled,16384);
        uint i=(8*t+h)*(t+1)+k;
        gaps[16*live+2ul*i]=as_type<uint>(int(b));
        gaps[16*live+2ul*i+1]=as_type<uint>(short2(dot-16384*a,scaled-16384*b));
    }
}
// Reconstruct the first quotient from the second division identity. Each
// signed quotient has two sign bounds, two remainder bounds and three flags.
inline uchar qk_digit(uint d,int score,short2 r){
    bool first=d<27;
    if(!first)d-=27;
    long v=first?(16384l*score+r.y)/1448:long(score),rem=first?r.x:r.y;
    uint limbs=first?8:7;long bound=first?0xffffffffl:0xfffffffl;
    int p=v>0,n=v<0;
    if(d<2*limbs){
        long slack=d<limbs?v-p+bound*n:bound*p-n-v;
        return uchar((slack>>(4*(d%limbs)))&15);
    }
    uint k=d-2*limbs;
    if(k<8)return uchar(((k<4?8191+rem+p:8191-rem+n)>>(4*(k%4)))&15);
    return uchar(k==8?p:k==9?n:1-p-n);
}
kernel void attention_columns(device const uint *gaps,device uchar *columns,device const uint *planes,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    uint n=(cfg.y<=1?1u:1u<<(32-clz(cfg.y-1))),col=cfg.x+i/4096,mask=planes[1],planes_used=popcount(mask),width=cfg.z?planes_used+52:4;
    uchar value=16;
    if(width){
        ulong index=ulong(col/width)*4096+i%4096;uint q=uint(index/(16*n)),h=uint(index/n%16),k=uint(index%n);
        if(q<cfg.y&&k<=q){
            ulong offset=16ul*cfg.y+2ul*((8*q+h)*(q+1)+k);
            int score=as_type<int>(gaps[offset]);uint gap=uint(as_type<int>(gaps[q*16+h])-score);
            uint key=min((gap+32)/64,4096u),j=col%width;
            if(cfg.z && j>=planes_used){
                value=qk_digit(j-planes_used,score,as_type<short2>(gaps[offset+1]));
            }else if(cfg.z){for(uint b=0;b<j;b++)mask&=mask-1;uint p=ctz(mask);uint2 bounds=gap_bounds(key);
                value=((p<8?gap-bounds.x:bounds.y-gap)>>(4*(p%8)))&15;
            }else value=(key>>(4*j))&15;
        }
    }
    columns[i]=value;
}
inline F attention_coord(device const F *point,uint j,uint t,uint global){
    if(j<global)return j<t?point[3+2*t-j]:F(0);
    j-=global;if(j<4)return point[3-j];
    j-=4;return j<t?point[3+t-j]:F(0);
}
kernel void attention_points(device const F *digit,device const F *addr,device const F *anchor,device F *out,
    constant uint2 &shape,uint j [[thread_index_in_threadgroup]]){
    if(j<4){out[j]=digit[j];out[16+j]=F(0);}
    if(j<12){out[4+j]=attention_coord(addr,j,shape.x,shape.y);out[20+j]=attention_coord(anchor,j,shape.x,shape.y);}
}


kernel void final_qk_digits(device const int *scores,device const uint *positions,device const uint *slots,
    device const short2 *rem,device uchar *out,constant uint2 &shape,uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint head=g%16,pos=positions[g/16];
    for(uint k=j;k<shape.y;k+=128){
        bool live=k<=pos;int score=live?scores[(pos*16+head)*shape.x+k]:0;
        short2 r=live?rem[(slots[pos]*16+head)*shape.y+k]:short2(0);
        for(uint d=0;d<52;d++)out[(g*shape.y+k)*52+d]=live?qk_digit(d,score,r):0;
    }
}

kernel void post_columns(device const int *archive,device uchar *out,device const uint *unused,constant uint3 &cfg,uint i [[thread_position_in_grid]]){
    bool wide=cfg.z==3;uint width=wide?13:11,col=cfg.x+i/4096,row=col/width,j=col%width;
    uchar digit=16;
    if(row<cfg.y){
        uint c=i%1024,h=c/128,part=(i/1024)%4;
        device const int *cell=archive+(wide?4112:2056)*row;
        long q=wide?cell[c]:cell[1+2*c],r=wide?((device const long*)(cell+1024))[c]:cell[2+2*c];
        long d=wide?long(((device const ulong*)(cell+3072))[h]):cell[cfg.z==2 && h?2048+h:0];
        long p=q>0,n=q<0;
        ulong vals[7]={ulong(q-p+0xfffffff*n),ulong(0xfffffff*p-n-q),ulong(2*r+d-1+p),
            ulong(d-1-2*r+n),ulong(p),ulong(n),ulong(1-p-n)};
        uint limbs=wide?3:2,slot=j<4?j/2:j<width-3?2+(j-4)/limbs:4+j-(width-3);
        uint limb=j<4?j%2:j<width-3?(j-4)%limbs:0;
        digit=(vals[slot]>>(4*part+16*limb))&15;
    }
    out[i]=digit;
}
kernel void post_point(device const F *channel,device F *out,constant uint &unused,uint j [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]){
    if(j<16)out[16*group+j]=j<4?F(0):j<14?(unused>=7?(j<11?channel[10-j]:word(unused==7?0:((unused-8)>>(j-11))&1)):channel[13-j]):j==14?scale_word(inverse_word(17),16):scale_word(inverse_word(257),256);
}

kernel void selected_projection_digits(device const int *q,device const int *rem,device const uint *pos,
    device uchar *digits,constant uint &width,uint i [[thread_position_in_grid]]){
    uint at=pos[i/width]*width+i%width;
    rounding_digits(q[at],rem[at],digits+25*i);
}

kernel void projection_archive(device const int *q,device const int *rem,device int *out,constant uint &stride,uint i [[thread_position_in_grid]]){
    device int *row=out+2056*(i/1024);uint c=i%1024;
    if(!c)row[0]=16384;
    uint at=(i/1024)*stride+c;
    row[1+2*c]=q[at];row[2+2*c]=rem[at];
}

kernel void mlp_rounding_archive(device const int *gate,device const int *up,device const int *product,
    device const int *lut,device const short2 *rem,device int *out,constant uint &rows,uint i [[thread_position_in_grid]]){
    uint row=i/3072,c=i%1024,section=(i%3072)/1024;
    int g=gate[i],u=up[i],v=product[i];
    int3 q=int3(g,u,v),r=int3(rem[i].x,rem[i].y,int(long(silu_value(g,lut))*u-long(v)*16384));
    for(uint k=0;k<3;k++){
        device int *dst=out+((3*k+section)*rows+row)*2056;
        if(c==0)dst[0]=16384;
        dst[1+2*c]=q[k];dst[2+2*c]=r[k];
    }
}

kernel void rounding_head_values(device const uchar *digits,device const F *basis,device F *out,
    constant uint &unused,uint g [[threadgroup_position_in_grid]],uint c [[thread_index_in_threadgroup]]){
    uint col=g/8,head=g%8;F v=0;
    for(uint plane=0;plane<4;plane++){uint j=plane*1024+c;uchar x=digits[col*4096+j+head*128];
        if(x<16)v=field_add(v,scale_word(basis[j],x));}
    threadgroup F sums[128]; sums[c]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n>>=1){if(c<n)sums[c]=field_add(sums[c],sums[c+n]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(c==0)out[g]=sums[0];
}

kernel void input_square_tail(device const Quartic *work,device F *messages,device ulong *digest,
    device F *points,device F *result,constant uint &pairs,uint j [[thread_index_in_threadgroup]]){
    threadgroup Quartic rows[256],sums[128];
    if(j<pairs){rows[j]=work[j];rows[j+pairs]=work[j+pairs];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=pairs;n;n>>=1){
        Quartic a={},b={},term={};
        if(j<n){a=rows[j];b=rows[j+n];term=square_coefficients(a,b);}
        sum4(sums,term,j);
        if(!j)bind_cubic(messages,digest,points,sums[0]);
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        if(j<n){F r=*points;rows[j]={fold(a.a,b.a,r),fold(a.b,b.b,r),fold(a.c,b.c,r),fold(a.d,b.d,r)};}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        messages+=3;points++;
    }
    if(!j)*result=rows[0].a;
}
