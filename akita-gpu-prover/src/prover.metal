#include <metal_stdlib>
using namespace metal;

// Akita q128, little-endian limbs.
using F = uint4;
constant uint complement = 0xffffa7f7u;
inline F normalize(F x) {
    if (all(x.yzw == uint3(0xffffffffu)) && x.x >= 0x5809u)
        return F(x.x - 0x5809u, 0, 0, 0);
    return x;
}
inline F carry(F x, ulong n) {
    for (uint i = 0; i < 4; ++i) {
        n += x[i]; x[i] = uint(n); n >>= 32;
    }
    // An overflow here leaves x below 2^32.
    if (n) x.x += complement;
    return normalize(x);
}
inline F add(F x, F y) {
    ulong c = 0;
    for (uint i = 0; i < 4; ++i) {
        c += ulong(x[i]) + y[i]; x[i] = uint(c); c >>= 32;
    }
    return carry(x, c * complement);
}
inline F subq(F x, F y) {
    F neg = F(0x5809u, ~0u, ~0u, ~0u);
    ulong borrow = 0;
    for (uint i=0; i<4; ++i) {
        ulong d = ulong(y[i]) + borrow;
        borrow = ulong(neg[i]) < d; neg[i] -= uint(d);
    }
    return add(x, neg);
}
inline F mul(F x, F y) {
    uint t[8] = {};
    for (uint i=0; i<4; ++i) {
        ulong c=0;
        for (uint j=0; j<4; ++j) {
            c += ulong(x[i])*y[j] + t[i+j]; t[i+j]=uint(c); c>>=32;
        }
        t[i+4]=uint(c);
    }
    F z; ulong c=0;
    for (uint j=0;j<4;++j) {
        c += ulong(t[j+4])*complement + t[j]; z[j]=uint(c); c>>=32;
    }
    // First fold can have a full 32-bit carry.
    ulong tail = c * complement;
    ulong lo = ulong(z.x) + uint(tail); z.x=uint(lo);
    ulong hi = ulong(z.y) + (tail >> 32) + (lo >> 32); z.y=uint(hi);
    ulong a = ulong(z.z) + (hi >> 32); z.z=uint(a);
    ulong b = ulong(z.w) + (a >> 32); z.w=uint(b);
    return carry(z,(b >> 32)*complement);
}
inline F fold(F a, F b, F r) { return add(a,mul(subq(b,a),r)); }

// Layout [factor][token], with token bit zero bound last. Each product has
// its own coefficient. The equality factor is maintained once for all terms.
struct Shape { uint half_count, stride, terms, round; };
kernel void token_sum(device const F *maps, device const F *coeff, device const F *eq_suffix,
                      device F *partial, constant Shape &s, uint i [[thread_position_in_grid]]) {
    if(i>=s.half_count) return;
    F a=0, b=0, c=0;
    for(uint m=0;m<s.terms;++m) {
        device const F *f=maps+2*m*s.stride+i, *g=f+s.stride;
        F f0=*f, g0=*g, f1=f[s.half_count], g1=g[s.half_count];
        a=add(a,mul(coeff[m],mul(f0,g0)));
        b=add(b,mul(coeff[m],mul(f1,g1)));
        c=add(c,mul(coeff[m],mul(subq(f1,f0),subq(g1,g0))));
    }
    F w=eq_suffix[s.half_count-1+i];
    partial[3*i]=mul(a,w); partial[3*i+1]=mul(b,w); partial[3*i+2]=mul(c,w);
}
kernel void token_fold(device F *maps, device const F *random, constant Shape &s,
                       uint2 id [[thread_position_in_grid]]) {
    if(id.x>=s.half_count || id.y>=2*s.terms) return;
    device F *x=maps+id.y*s.stride+id.x;
    *x=fold(*x,x[s.half_count],random[s.round]);
}
kernel void token_weights(device const F *point, device F *weights, constant uint &bits,
                          uint i [[thread_position_in_grid]]) {
    if(i>=(1u<<bits)-1) return;
    uint n=31-clz(i+1), index=i+1-(1u<<n);
    F product=F(1,0,0,0);
    for(uint j=0;j<n;++j) {
        F p=point[bits-1-j];
        product=mul(product,(index>>j)&1 ? p : subq(F(1,0,0,0),p));
    }
    weights[i]=product;
}
constant uint iv[] = {
0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
constant uint rc[] = {
0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
0xe49b69c1u, 0xefbe4786u, 0xfc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x6ca6351u, 0x14292967u,
0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
inline uint rr(uint x,uint n) { return (x>>n)|(x<<(32-n)); }
inline uint swap32(uint x) { return as_type<uint>(as_type<uchar4>(x).wzyx); }
inline void hash_block(thread uint *h, thread uint *w) {
    uint a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];
    for(uint i=0;i<64;++i) {
        if(i>=16) {
            uint x=w[(i+1)%16], y=w[(i+14)%16];
            w[i%16]+=(rr(x,7)^rr(x,18)^(x>>3))+w[(i+9)%16]+(rr(y,17)^rr(y,19)^(y>>10));
        }
        uint t=z+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^(~e&g))+rc[i]+w[i%16];
        uint u=(rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c));
        z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
}
// SHA256(previous 32 bytes || q(0) || q(1) || quadratic coefficient).
// Field encodings are canonical little endian. State remains in device memory.
kernel void token_challenge(device const F *partial, device uint *digest, device F *proof,
                            device F *random, constant Shape &s, uint lane [[thread_index_in_threadgroup]]) {
    threadgroup F totals[128];
    for(uint k=0;k<3;++k) {
        F v=0;
        for(uint i=lane;i<s.half_count;i+=128) v=add(v,partial[3*i+k]);
        totals[lane]=v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint stride=64;stride;stride/=2) {
            if(lane<stride) totals[lane]=add(totals[lane],totals[lane+stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(!lane) proof[3*s.round+k]=totals[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane) return;
    uint h[8],w[16];
    for(uint i=0;i<8;++i) { h[i]=iv[i]; w[i]=swap32(digest[i]); }
    for(uint i=0;i<8;++i) w[i+8]=swap32(proof[3*s.round+i/4][i%4]);
    hash_block(h,w);
    for(uint i=0;i<16;++i) w[i]=0;
    for(uint i=0;i<4;++i) w[i]=swap32(proof[3*s.round+2][i]);
    w[4]=0x80000000u; w[15]=640; hash_block(h,w);
    for(uint i=0;i<8;++i) digest[i]=swap32(h[i]);
    random[s.round]=normalize(F(digest[0],digest[1],digest[2],digest[3]));
}

// Contract token rows of X and output rows of W independently. Their
// remaining common axis is the input channel consumed by the sumcheck.
kernel void projection_maps(device const int *x, device const short *w,
                            device const F *token, device const F *channel,
                            device F *maps, constant uint4 &shape,
                            uint2 id [[thread_position_in_grid]]) {
    uint j=id.x;
    if(j>=shape.w) return;
    uint rows=id.y ? shape.y : shape.x;
    F sum=0;
    for(uint i=0;j<shape.z && i<rows;++i) {
        int v=id.y ? w[i*shape.z+j] : x[i*shape.z+j];
        F product=mul(id.y ? channel[i] : token[i],F(uint(abs(v)),0,0,0));
        sum=v<0 ? subq(sum,product) : add(sum,product);
    }
    maps[id.y*shape.w+j]=sum;
}
kernel void evaluation_weights(device const F *point, device F *out, constant uint2 &shape,
                               uint i [[thread_position_in_grid]]) {
    if(i>=shape.x) return;
    F w=F(1,0,0,0);
    for(uint j=0;j<shape.y;++j) {
        F p=point[shape.y-1-j];
        w=mul(w,(i>>j)&1 ? p : subq(F(1,0,0,0),p));
    }
    out[i]=w;
}

inline long divide_nearest(long v, long d) {
    long q=(long(abs(v))+d/2)/d;
    return v<0 ? -q : q;
}
inline int activation(long v,device atomic_uint *status) {
    if(v<=-(1l<<28) || v>=(1l<<28)) atomic_store_explicit(status,1u,memory_order_relaxed);
    return int(v);
}
inline int bf14(ushort bits) {return int(round(as_type<float>(uint(bits)<<16)*16384.0f));}
kernel void quantize(device ushort *bits,device atomic_uint *status,constant uint &count,uint i [[thread_position_in_grid]]) {
    if(i>=count)return;
    float v=round(as_type<float>(uint(bits[i])<<16)*16384.0f);
    if(!(v>=-32768.0f && v<=32767.0f)){atomic_store_explicit(status,1u,memory_order_relaxed);return;}
    bits[i]=as_type<ushort>(short(v));
}
kernel void embed_rows(device const short *w,device const uint *ids,device int *out,
                       constant uint &rows,uint i [[thread_position_in_grid]]) {
    if(i<1024*rows) out[i]=w[ids[i/1024]*1024+i%1024];
}
inline ulong root_floor(ulong v){
    ulong r=ulong(sqrt(float(v)));
    while((r+1)*(r+1)<=v) ++r;
    while(r*r>v) --r;
    return r;
}
kernel void rms(device const int *x,device const ushort *w,device int *out,device atomic_uint *status,
                constant uint &width,uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ulong2 sums[128];ulong2 sum=0;
    for(uint j=lane;j<width;j+=128){long a=x[row*width+j];ulong square=ulong(a*a);sum+=ulong2(square/width,square%width);}
    sums[lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=64;d;d/=2){if(lane<d)sums[lane]+=sums[lane+d];threadgroup_barrier(mem_flags::mem_threadgroup);}
    long den=long(root_floor(sums[0].x+(sums[0].y+width/2)/width+268));
    for(uint j=lane;j<width;j+=128)out[row*width+j]=activation(divide_nearest(long(x[row*width+j])*bf14(w[j]),den),status);
}
kernel void project_q14(device const int *x,device const short *w,device int *out,device atomic_uint *status,
                        constant uint3 &shape,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint row=tile.y*8+lane/16,col=tile.x*16+lane%16;
    threadgroup int a[8][32];threadgroup short b[16][32];long dot=0;
    for(uint k=0;k<shape.y;k+=32){
        for(uint t=lane;t<256;t+=128){
            uint r=tile.y*8+t/32;
            a[t/32][t%32]=r<shape.x?x[r*shape.y+k+t%32]:0;
        }
        for(uint t=lane;t<512;t+=128)b[t/32][t%32]=w[(tile.x*16+t/32)*shape.y+k+t%32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<32;++j) dot+=long(a[lane/16][j])*b[lane%16][j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(row<shape.x)out[row*shape.z+col]=activation(divide_nearest(dot,16384),status);
}
kernel void rotate_pair(device int *x,device const int2 *table,device atomic_uint *status,constant uint2 &shape,uint i [[thread_position_in_grid]]){
    if(i>=shape.x*shape.y*64)return;
    uint j=2*(i/64)*64+i%64;int2 cs=table[i/(shape.y*64)*64+i%64];
    long a=x[j],b=x[j+64];
    x[j]=activation(divide_nearest(a*cs.x-b*cs.y,16384),status);
    x[j+64]=activation(divide_nearest(a*cs.y+b*cs.x,16384),status);
}
kernel void causal_scores(device const int *q,device const int *k,device int *score,device atomic_uint *status,
                          constant uint &n,uint i [[thread_position_in_grid]]) {
    uint t=i/(16*n),h=i/n%16,s=i%n;if(t>=n || s>t)return;
    long dot=0;
    for(uint j=0;j<128;++j)dot+=long(q[(16*t+h)*128+j])*k[(8*s+h/2)*128+j];
    score[(t*(t+1)/2+s)*16+h]=activation(divide_nearest(divide_nearest(dot,16384)*1448,16384),status);
}
kernel void attend(device int *score,device const int *v,device const int *lut,device int *out,
                   constant uint &n,uint2 id [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint t=id.y,h=id.x;device int *s=score+t*(t+1)/2*16+h;
    threadgroup int mx[128];threadgroup long denom[128];int m=INT_MIN;
    for(uint j=lane;j<=t;j+=128)m=max(m,s[16*j]);mx[lane]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=64;k;k/=2){if(lane<k)mx[lane]=max(mx[lane],mx[lane+k]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    long d=0;
    for(uint j=lane;j<=t;j+=128){uint a=(mx[0]-s[16*j]+32)/64;int p=a<4096?lut[a]:0;s[16*j]=p;d+=p;}
    denom[lane]=d;threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(uint k=64;k;k/=2){if(lane<k)denom[lane]+=denom[lane+k];threadgroup_barrier(mem_flags::mem_threadgroup);}
    long sum=0;for(uint j=0;j<=t;++j)sum+=long(s[j*16])*v[(8*j+h/2)*128+lane];
    out[(16*t+h)*128+lane]=int(divide_nearest(sum,denom[0]));
}
kernel void gated(device int *g,device const int *up,device const int *table,device atomic_uint *status,
                  constant uint &count,uint i [[thread_position_in_grid]]){
    if(i>=count)return;int idx=int(divide_nearest(g[i],64));
    int v=idx < -4096 ? 0 : idx>4096 ? g[i] : table[idx+4096];
    g[i]=activation(divide_nearest(long(v)*up[i],16384),status);
}
kernel void residual(device const int *a,device const int *b,device int *out,device atomic_uint *status,
                     constant uint &count,uint i [[thread_position_in_grid]]){
    if(i<count)out[i]=activation(long(a[i])+b[i],status);
}
kernel void winner(device const int *x,device const short *w,device const uint *pos,device long2 *out,
                   constant uint &vocab,uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint id=tile.x*128+lane; long sum=0;
    if(id<vocab)for(uint i=0;i<1024;++i)sum+=long(x[pos[tile.y]*1024+i])*w[id*1024+i];
    threadgroup long scores[128];threadgroup uint ids[128];
    scores[lane]=id<vocab?divide_nearest(sum,16384):LONG_MIN;ids[lane]=id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=64;d;d/=2){if(lane<d && (scores[lane+d]>scores[lane] || (scores[lane+d]==scores[lane] && ids[lane+d]<ids[lane]))){scores[lane]=scores[lane+d];ids[lane]=ids[lane+d];}threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)out[tile.y*((vocab+127)/128)+tile.x]=long2(scores[0],ids[0]);
}
kernel void select_id(device const long2 *tiles,device uint *out,constant uint2 &shape,uint row [[thread_position_in_grid]]){
    if(row>=shape.y)return;uint stride=shape.x;long2 best=tiles[row*stride]; for(uint j=1;j<stride;++j){long2 v=tiles[row*stride+j];if(v.x>best.x)best=v;} out[row]=best.y;
}

inline F signed_scale(F a,int v){
    F t=mul(a,F(uint(abs(v)),0,0,0));return v<0?subq(F(0),t):t;
}
// Each group of rows is contracted independently to keep the vocabulary
// dimension parallel. Both stages read adjacent weight columns together.
kernel void head_tile(device const short *w,device const F *eq,device F *parts,
                      constant uint &rows,uint2 id [[thread_position_in_grid]]){
    uint lo=id.y*128;F v=0;
    for(uint i=lo;i<min(lo+128,rows);++i)v=add(v,signed_scale(eq[i],w[i*1024+id.x]));
    parts[id.y*1024+id.x]=v;
}
kernel void head_columns(device const F *parts,device const int *hidden,device const short *w,
                         device F *maps,device F *dots,constant uint3 &p,uint j [[thread_position_in_grid]]){
    F v=0;for(uint i=0;i<p.x;++i)v=add(v,parts[i*1024+j]);
    int x=hidden[p.y*1024+j], weight=w[p.z*1024+j];
    maps[j]=signed_scale(F(1,0,0,0),x);maps[1024+j]=v;
    dots[j]=signed_scale(maps[j],weight);dots[1024+j]=signed_scale(v,x);
}
inline F absorb_pair(device uint *digest,F first,F second){
    uint h[8],w[16];
    for(uint i=0;i<8;++i){h[i]=iv[i];w[i]=swap32(digest[i]);w[i+8]=swap32((i<4?first[i]:second[i-4]));}
    hash_block(h,w);for(uint i=0;i<16;++i)w[i]=0;w[0]=0x80000000;w[15]=512;hash_block(h,w);
    for(uint i=0;i<8;++i)digest[i]=swap32(h[i]);
    return normalize(F(digest[0],digest[1],digest[2],digest[3]));
}
kernel void head_bind(device const F *dots,device F *claims,device uint *digest,
                      constant uint &width,uint lane [[thread_index_in_threadgroup]]){
    threadgroup F sums[128];
    for(uint k=0;k<2;++k){
        F v=0;for(uint i=lane;i<width;i+=128)v=add(v,dots[k*width+i]);
        sums[lane]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint d=64;d;d/=2){if(lane<d)sums[lane]=add(sums[lane],sums[lane+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
        if(!lane)claims[k]=sums[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane)return;
    claims[2]=absorb_pair(digest,claims[0],claims[1]);
}
kernel void head_mix(device F *maps,device const F *claims,device const short *w,
                     constant uint &id,uint j [[thread_position_in_grid]]){
    maps[1024+j]=add(maps[1024+j],signed_scale(claims[2],w[id*1024+j]));
}

// In the same command buffer, continue the head transcript into final RMSNorm.
// Each summand uses the previous challenge's equality weight before folding.
kernel void norm_products(device const int *residual,device const ushort *scale,
                          device const F *axis,device F *maps,device F *dots,
                          device const F *head,device uint *digest,constant uint &row,
                          uint i [[thread_position_in_grid]]) {
    F x=signed_scale(F(1,0,0,0),residual[row*1024+i]);
    F factor=signed_scale(axis[i],bf14(scale[i]));
    maps[i]=x;maps[1024+i]=factor;
    dots[i]=mul(x,factor);dots[1024+i]=mul(x,x);
    if(!i)absorb_pair(digest,head[0],head[1024]);
}
kernel void norm_mix(device F *maps,device const F *claims,constant uint &width,uint j [[thread_position_in_grid]]){
    maps[width+j]=add(maps[width+j],mul(claims[2],maps[j]));
}

inline ulong rol64(ulong x,uint n){return (x<<n)|(x>>((64-n)%64));}
inline void keccak(thread ulong *a){
    uchar rcbit=1;
    for(uint round=0;round<24;++round){
        ulong parity[5];for(uint x=0;x<5;++x)parity[x]=a[x]^a[x+5]^a[x+10]^a[x+15]^a[x+20];
        for(uint x=0;x<5;++x){ulong d=parity[(x+4)%5]^rol64(parity[(x+1)%5],1);for(uint y=0;y<5;++y)a[5*y+x]^=d;}
        uint x=1,y=0;ulong v=a[1];
        for(uint t=0;t<24;++t){uint nx=y,ny=(2*x+3*y)%5;ulong old=a[5*ny+nx];a[5*ny+nx]=rol64(v,((t+1)*(t+2)/2)%64);v=old;x=nx;y=ny;}
        for(uint j=0;j<25;j+=5){ulong b[5];for(uint i=0;i<5;++i)b[i]=a[j+i];for(uint i=0;i<5;++i)a[j+i]=b[i]^((~b[(i+1)%5])&b[(i+2)%5]);}
        for(uint j=0;j<7;++j){if(rcbit&1)a[0]^=1ul<<((1u<<j)-1);rcbit=uchar((rcbit<<1)^((rcbit&128)?0x71:0));}
    }
}
// SHAKE256 pages are independent; candidate words continue across rate blocks.
kernel void akita_page(device const uchar *frame,device F *out,constant uint2 &p,uint page [[thread_position_in_grid]]){
    if(page*4096>=p.x)return;
    ulong a[25]={};uint off=0;
    for(uint i=0;i<p.y+8;++i){
        uchar b=i<p.y?frame[i]:uchar(ulong(page)>>(8*(i-p.y)));
        a[off/8]^=ulong(b)<<(8*(off%8));if(++off==136){keccak(a);off=0;}
    }
    a[off/8]^=0x1ful<<(8*(off%8));a[16]^=1ul<<63;keccak(a);
    uint word=0;
    for(uint i=page*4096;i<min(p.x,(page+1)*4096);){
        F v;
        for(uint j=0;j<4;++j){if(word==34){keccak(a);word=0;}v[j]=uint(a[word/2]>>(32*(word%2)));++word;}
        if(!all(v.yzw==uint3(~0u)) || v.x<0x5809u)out[i++]=v;
    }
}
inline F group_sum(F v,threadgroup F *tmp,uint lane){
    tmp[lane]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=64;d;d/=2){if(lane<d)tmp[lane]=add(tmp[lane],tmp[lane+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    return tmp[0];
}
// Negacyclic products of sparse k=16 address columns.
kernel void akita_inner(device const uchar *addr,device const F *key,device F *image,constant uint3 &p,
                        uint2 id [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint degree=p.x,cols=p.y,ranks=p.z,rank=id.y%ranks,block=id.y/ranks;
    F v=0;
    for(uint j=lane;j<degree*cols/16;j+=128){
        uint digit=addr[block*(degree*cols/16)+j];if(digit==16)continue;
        uint k=16*(j%(degree/16))+digit, col=j/(degree/16);
        F a=key[(rank*cols+col)*degree+((id.x-k)&(degree-1))];
        v=id.x<k?subq(v,a):add(v,a);
    }
    threadgroup F tmp[128];v=group_sum(v,tmp,lane);if(!lane)image[id.y*degree+id.x]=v;
}
kernel void akita_digits(device const F *image,device char *digits,constant uint &count,uint i [[thread_position_in_grid]]){
    if(i>=count)return;
    F x=image[i];
    if(x.w>0x7fffffffu || (x.w==0x7fffffffu && x.z==~0u && x.y==~0u && x.x>0x80002c04u)){
        ulong c=complement;for(uint j=0;j<4;++j){c+=x[j];x[j]=uint(c);c>>=32;}
    }
    for(uint d=0;d<43;++d){
        int digit=int((x.x+4)&7)-4;
        digits[(i/128*43+d)*128+i%128]=char(digit);
        uint neg=x.w&0x80000000u;
        ulong c=4;for(uint j=0;j<4;++j){c+=x[j];x[j]=uint(c);c>>=32;}
        x=F((x.x>>3)|(x.y<<29),(x.y>>3)|(x.z<<29),(x.z>>3)|(x.w<<29),(x.w>>3)|(neg && !c?0xe0000000u:0));
    }
}
// Each outer slice reads the same contiguous block range from every polynomial.
kernel void akita_outer(device const char *digits,device const F *key,device F *out,constant uint3 &p,
                        uint2 id [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint per=p.x/p.y; F v=0;
    for(uint j=lane;j<p.z*per;j+=128){
        uint col=j/128, k=j%128;
        int d=digits[(j/per)*p.x+id.y*per+j%per];
        if(d)v=add(v,signed_scale(key[col*128+((id.x-k)&127)],id.x<k?-d:d));
    }
    threadgroup F tmp[128];v=group_sum(v,tmp,lane);if(!lane)out[id.y*128+id.x]=v;
}
kernel void akita_compress(device const F *input,device const F *key,device F *out,constant uint2 &p,
                           uint j [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F v=0;
    for(uint i=lane;i<p.x*128;i+=128){
        uint bit=i/p.x, index=i%p.x, k=i%p.y;F neg=subq(F(0),input[index]);
        if((neg[bit/32]>>(bit%32))&1){
            F a=key[(i/p.y)*p.y+((j-k)&(p.y-1))];v=j<k?add(v,a):subq(v,a);
        }
    }
    threadgroup F tmp[128];v=group_sum(v,tmp,lane);if(!lane)out[j]=v;
}

kernel void akita_open_block(device const uchar *address,device const F *columns,device F *out,
                             constant uint2 &shape,uint2 id [[thread_position_in_grid]]){
    uint j=id.x,block=id.y,degree=shape.x;F x=0;
    device const uchar *a=address+block*degree/16*shape.y+j/16;
    for(uint col=0;col<shape.y;++col)if(a[col*degree/16]==j%16)x=add(x,columns[col]);
    out[block*degree+j]=x;
}
kernel void akita_evaluation(device const F *blocks,device const F *channel,device const F *row,device F *out,
                             constant uint2 &shape,uint poly [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F x=0;uint n=shape.x*shape.y;
    for(uint i=lane;i<n;i+=128)x=add(x,mul(blocks[poly*n+i],mul(channel[i%shape.x],row[i/shape.x])));
    threadgroup F tmp[128];x=group_sum(x,tmp,lane);if(!lane)out[poly]=x;
}

// Keep only the unsigned distance below the winning rounded logit's upper bound.
kernel void greedy_distances(device const int *hidden,device const short *w,device ulong *dist,
                             device atomic_uint *status,constant uint2 &query,uint i [[thread_position_in_grid]]){
    if(i>=151936)return;
    device const int *x=hidden+query.x*1024;
    threadgroup long best;
    if(i%128==0){long dot=0;for(uint k=0;k<1024;++k)dot+=long(x[k])*w[query.y*1024+k];best=divide_nearest(dot,16384);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long dot=0;for(uint k=0;k<1024;++k)dot+=long(x[k])*w[i*1024+k];
    long limit=best-long(i<query.y);
    long d=limit*16384+8192-long(limit>=0)-dot;
    if(d<0 || ulong(d)>=(1ul<<56))atomic_store_explicit(status,1u,memory_order_relaxed);
    dist[i]=ulong(d);
}
kernel void greedy_addresses(device const ulong *dist,device uchar *addr,constant uint &group,uint i [[thread_position_in_grid]]){
    uint poly=group*47+i/4096, id=(poly%38)*4096+i%4096, digit=poly/38;
    addr[i]=(digit<14 && id<151936)?uchar((dist[id]>>(4*digit))&15):16;
}

kernel void digit_histogram(device const uchar *addr,device const F *rows,device F *bins,
                            constant uint &group,uint2 id [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    F sum=0;
    for(uint i=lane;i<4096;i+=128)if(addr[id.y*4096+i]==id.x)sum=add(sum,rows[i]);
    threadgroup F tmp[128];sum=group_sum(sum,tmp,lane);
    if(!lane)bins[(group*47+id.y)*16+id.x]=sum;
}
kernel void digit_maps(device const F *bins,device const F *tiles,device F *maps,constant uint &count,
                       uint id [[thread_position_in_grid]]){
    if(id>=16)return;
    F v=0,scale=F(1,0,0,0);
    for(uint d=0;d<14;++d){
        F t=0;for(uint j=0;j<38;++j)t=add(t,mul(tiles[j],bins[(d*38+j)*16+id]));
        v=add(v,mul(scale,t));scale=mul(scale,F(16,0,0,0));
    }
    maps[id]=v;maps[id+16]=F(id,0,0,0);
}
kernel void greedy_ring_axis(device const F *token,device const F *digit,device F *axis,
                             constant uint &degree,uint i [[thread_position_in_grid]]){
    if(i>=degree)return;F w=F(1,0,0,0);
    for(uint j=0;j<7;++j){F r=j<4?digit[3-j]:token[21-j];w=mul(w,(i>>j)&1?r:subq(F(1,0,0,0),r));}
    axis[i]=w;
}

// z is the product modulo X^degree+1. The coefficient of X^(degree+j)
// before reduction contributes with the opposite sign to z[j].
kernel void root_response(device const uchar *addr,device const short *coins,device int *total,
                          device int *wrapped,device char *digits,device atomic_uint *status,
                          constant uint4 &s,uint2 id [[thread_position_in_grid]]) {
    uint degree=s.x,cols=s.y,blocks=s.z,polys=s.w,terms=degree==512?19:31,depth=degree==512?2:3;
    uint chunk=id.y, col=id.x/degree,j=id.x%degree;
    int low=0,high=0;
    for(uint b=chunk*blocks/8;b<(chunk+1)*blocks/8;++b)
        for(uint p=0;p<polys;++p){
            uint block=p*blocks+b;device const uchar *a=addr+(block*cols+col)*degree/16;
            for(uint t=0;t<terms;++t){
                int c=coins[block*terms+t];uint shift=abs(c)-1, src=(degree+j-shift)%degree;
                if(a[src/16] != src%16)continue;
                if(shift>j)high+=c>0?1:-1;else low+=c>0?1:-1;
            }
        }
    uint index=chunk*cols*degree+id.x;
    wrapped[index]=high;int v=low-high;total[index]=v;
    for(uint d=0;d<depth;++d){
        int x=((v+4)&7)-4; digits[((chunk*cols+col)*depth+d)*degree+j]=char(x);v=(v-x)/8;
    }
    if(v)atomic_store_explicit(status,1u,memory_order_relaxed);
}
kernel void root_quotients(device const int *z,device const int *wrapped,device const F *cols_eq,
                           device const F *image,device const F *key,device const short *coins,
                           device F *packing,device F *inner,constant uint4 &s,
                           uint2 id [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint degree=s.x,cols=s.y,blocks=s.z,polys=s.w,terms=degree==512?19:31,ranks=degree==512?1:3;
    uint j=id.x,rank=id.y;F q=0;
    threadgroup F tmp[128];
    if(!rank){
        for(uint col=lane;col<cols;col+=128){
            int h=0;for(uint c=0;c<8;++c)h+=wrapped[(c*cols+col)*degree+j];
            q=add(q,signed_scale(cols_eq[col],h));
        }
        q=group_sum(q,tmp,lane);if(!lane)packing[j]=q;threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    q=0;
    for(uint i=lane;i<blocks*polys*terms;i+=128){
        int c=coins[i];uint shift=abs(c)-1;
        if(shift>j){F a=image[(i/terms*ranks+rank)*degree+degree+j-shift];q=c>0?add(q,a):subq(q,a);}
    }
    for(uint i=lane;i<cols*(degree-1-j);i+=128){
        uint col=i/(degree-1-j), coeff=j+1+i%(degree-1-j);
        int value=0;for(uint c=0;c<8;++c)value+=z[(c*cols+col)*degree+coeff];
        q=subq(q,signed_scale(key[(rank*cols+col)*degree+degree+j-coeff],value));
    }
    q=group_sum(q,tmp,lane);if(!lane)inner[rank*degree+j]=q;
}
