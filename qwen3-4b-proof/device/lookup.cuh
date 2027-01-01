#pragma once
#include "screen.cuh"

namespace q4 {
constexpr int NF=L*19,NO=L*8,BITS=18;
D int ff_tile(int b){return MD+STRIP*(b/19)+5*(b%19);}
D int out_tile(int b){return MD+STRIP*(b/8)+OM+5*(b%8);}
// F5623. Each lane sees 80 ordinary signed weights. Center the four
// 32-bit limbs before the dot and restore their common bias once.
D E project(Model m,int tile,int row,const E* c){
    I a=0,h=0,d=0,k=0,ws=0;
    #pragma unroll 1
    for(int b=0;b<5;b++){
        auto w=m.w+size_t(tile+b)*TILE+row*K;
        #pragma unroll 4
        for(int j=lane();j<K;j+=32){
            E t=c[b*K+j];int u=w[j];
            a+=I(int(U32(t.c0)^0x80000000u))*u;
            h+=I(int(U32(t.c0>>32)^0x80000000u))*u;
            d+=I(int(U32(t.c1)^0x80000000u))*u;
            k+=I(int(U32(t.c1>>32)^0x80000000u))*u;
            ws+=u;
        }
    }
    I bias=ws*2147483648LL;
    E v{add(mod(a+bias),reduce(wide(mod(h+bias),1ull<<32))),
        add(mod(d+bias),reduce(wide(mod(k+bias),1ull<<32)))};
    return warp(v);
}
struct Test{
    Prefix prefix;
    Keys keys;
    E *masses,*down,*values,*z;
    D E ff(int b,int t)const{return prefix.time[t]*prefix.suffix[b/19*2+2];}
    D E att(int head,int t)const{return times(prefix.time[t]*prefix.suffix[head/32*2+1],64);}
    D E* tags(int head,int t)const{return masses+2*(t*A+head);}
    D E gate(Trace x,int b,int t,int col)const{
        E w=times(down[b*K+col],x.up[b*M+t*K+col]);
        return ONE+*z*ff(b,t)*w;
    }
    D E gap(int head,int t,int k)const{
        auto q=tags(head,t);
        return ONE+*z*(att(head,t)*(values[head*T+k]-values[head*T+t])+q[0]+*z*q[1]);
    }
    D E key(int i)const{return i<GAP?MARK+num(i):num(keys.gate(i));}
    D E label(Model m,int i)const{
        return i<GAP?num(mass(m.c,i-1))+times(*z,m.c->mass[i]):times(*z,m.activation(keys.gate(i)));
    }
};
inline Test make_test(Program& p,Prefix prefix,Keys keys){
    return {prefix,keys,factored(p,T,2*A),p.a.get<E>((NF+NO)*K),p.a.get<E>(A*T),nullptr};
}
G void down_rows(Model m,Test a){
    for(int i=gid()/32;i<(NF+NO)*K;i+=stride()/32){
        int b=i/K;
        int tile=b<NF?ff_tile(b)+DM:out_tile(b-NF);
        E v=project(m,tile,i%K,a.prefix.channel);
        if(!lane())a.down[i]=v;
    }
}
D int value_at(Trace x,const Constants* c,int b,int t,int j){
    int l=b/32,h=b%32/4;
    return x.read(Y+l*12+10,idx(t,h*128+j))*(1<<c->exp[l][40+h]);
}
G void out_values(Trace x,const Constants* c,Test a){
    for(int i=gid()/32;i<A*T;i+=stride()/32){
        int b=i/T,t=i%T;E v{};
        auto w=a.down+NF*K+b*128;
        #pragma unroll
        for(int j=lane();j<128;j+=32)addto(v,times(w[j],value_at(x,c,b,t,j)));
        v=warp(v);
        if(!lane())a.values[i]=v;
    }
}
G void ff_other(E* out,Trace x,Model m){
    I v=0;
    for(int i=gid();i<NF*M;i+=stride())v+=m.activation(x.gate[i]);
    v=all(v);
    if(!threadIdx.x){
        auto w=out+3*blockIdx.x;
        w[0]={};w[1]=num(v);w[2]={};
    }
}
// Apply the common row coefficient after the value sum.
G void att_dot(E* out,Trace x,const Constants* c,Test a){
    E y[3]{};
    for(int i=gid()/32;i<A*T;i+=stride()/32){
        int t=i%T,b=i/T;
        E v{};
        for(int k=lane();k<=t;k+=32){
            int n=mass(c,x.read_gap(b,t,k)-1);
            if(n)addto(v,times(a.values[b*T+k]-a.values[i],n));
        }
        v=warp(v);
        if(!lane()){
            auto r=x.rows[i];auto tags=a.tags(b,t);
            addto(y[0],num(r.prev));addto(y[1],num(r.total)+times(tags[0],r.prev)+a.att(b,t)*v);
            addto(y[2],times(tags[1],r.total));
        }
    }
    sums(y,out+3*blockIdx.x);
}
inline void other(Program& p,Test& a){
    Scope tmp(p.a);
    auto s=p.s;
    down_rows<<<4096,256,0,s>>>(p.model,a);
    out_values<<<4096,256,0,s>>>(p.x,p.model.c,a);
    auto part=p.a.get<E>(3*65536);
    ff_other<<<32768,256,0,s>>>(part,p.x,p.model);
    att_dot<<<32768,256,0,s>>>(part+3*32768,p.x,p.model.c,a);
    p.total<3>(p.emit(3),part,65536);
    a.z=p.draw();
}
constexpr int LIVES=(NF+A)*M+A*(T/2), RESERVED=1856*M;
struct Rows{E* gate;E* intercept;E* slope;};
G void prepare_weights(Rows r,Test a){
    for(int i=gid();i<NF*T;i+=stride())r.gate[i]=*a.z*a.ff(i/T,i%T);
    for(int i=gid();i<A*T;i+=stride()){
        int b=i/T,t=i%T;
        auto q=a.tags(b,t);
        E slope=*a.z*a.att(b,t);
        r.slope[i]=slope;
        r.intercept[i]=ONE+*a.z*(q[0]+*a.z*q[1])-slope*a.values[i];
    }
}
// F5616–F5619. The two whole words have independent atomic orders.
// Accumulate both wrap counts in one word. Read after both kernels.
static_assert(LIVES<(1<<30));
struct WeightedBins {
    Bins b;
    D void put(int i,E v)const{
        if(b.single){b.put(i,v);return;}
        auto p=b.data+4*i;
        Word a=atomicAdd(p,Word(v.c0)),c=atomicAdd(p+1,Word(v.c1));
        Word flags=Word(a+v.c0<a)|(Word(c+v.c1<c)<<32);
        if(flags)atomicAdd(p+2,flags);
    }
    D void put_coalesced(int i,E v)const{
        unsigned mask=__match_any_sync(FULL,i);
        if(mask==FULL){
            v=warp(v);
            if(!lane())put(i,v);
            return;
        }
        int leader=__ffs(mask)-1;
        if(__popc(mask)>1){
            unsigned rem=mask^(1u<<leader);
            while(rem){
                int src=__ffs(rem)-1;
                E other{__shfl_sync(mask,v.c0,src),__shfl_sync(mask,v.c1,src)};
                if(lane()==leader)addto(v,other);
                rem&=rem-1;
            }
        }
        if(lane()==leader)put(i,v);
    }
    D E at(int i)const{
        if(b.single)return b.at(i);
        auto p=b.data+4*i;
        return {reduce({p[0],U32(p[2])}),reduce({p[1],p[2]>>32})};
    }
};
D void smem_put(Word* slo,Word* shi,Word* sc,int sidx,E v){
    Word a=atomicAdd(slo+sidx,Word(v.c0)),c=atomicAdd(shi+sidx,Word(v.c1));
    Word flags=Word(a+v.c0<a)|(Word(c+v.c1<c)<<32);
    if(flags)atomicAdd(sc+sidx,flags);
}
D E warp_coalesce_leader(int idx,E v,bool& is_leader){
    unsigned mask=__match_any_sync(FULL,idx);
    if(mask==FULL){
        v=warp(v);
        is_leader=!lane();
        return v;
    }
    int leader=__ffs(mask)-1;
    if(__popc(mask)>1){
        unsigned rem=mask^(1u<<leader);
        while(rem){
            int src=__ffs(rem)-1;
            E other{__shfl_sync(mask,v.c0,src),__shfl_sync(mask,v.c1,src)};
            if(lane()==leader)addto(v,other);
            rem&=rem-1;
        }
    }
    is_leader=(lane()==leader);
    return v;
}
G void ff_hist(Trace x,Test a,WeightedBins bin,Rows r){
    __shared__ Word slo[512],shi[512],sc[512];
    bool use_smem=!bin.b.single;
    if(use_smem){
        for(int i=threadIdx.x;i<512;i+=256)slo[i]=shi[i]=sc[i]=0;
        __syncthreads();
    }
    for(int i=gid();i<NF*M;i+=stride()){
        int b=i/M,t=i%M/K,g=x.gate[i];
        E w=ONE+r.gate[b*T+t]*times(a.down[b*K+i%K],x.up[i]);
        int idx=a.keys.index(g);
        bool is_leader;
        w=warp_coalesce_leader(idx,w,is_leader);
        if(is_leader){
            unsigned sidx=unsigned(idx-(GAP+BELOW-256));
            if(use_smem&&sidx<512u)smem_put(slo,shi,sc,int(sidx),w);
            else bin.put(idx,w);
        }
    }
    if(use_smem){
        __syncthreads();
        for(int i=threadIdx.x;i<512;i+=256){
            if(slo[i]|shi[i]|sc[i]){
                E v{reduce({slo[i],U32(sc[i])}),reduce({shi[i],sc[i]>>32})};
                bin.put(GAP+BELOW-256+i,v);
            }
        }
    }
}
G void att_hist(Trace x,Test a,WeightedBins bin,Rows r){
    __shared__ Word slo[512],shi[512],sc[512];
    bool use_smem=!bin.b.single;
    if(use_smem){
        for(int i=threadIdx.x;i<512;i+=256)slo[i]=shi[i]=sc[i]=0;
        __syncthreads();
    }
    for(int i=gid();i<A*M;i+=stride()){
        int b=i/M,k=i%T,t=i%M/T+T/2;
        if(k>t){k=T-1-k;t=T-1-t;}
        int j=b*T+t;
        int g=x.read_gap(b,t,k);
        E w=r.intercept[j]+r.slope[j]*a.values[b*T+k];
        bool is_leader;
        w=warp_coalesce_leader(g,w,is_leader);
        if(is_leader){
            if(use_smem&&unsigned(g)<512u)smem_put(slo,shi,sc,g,w);
            else bin.put(g,w);
        }
    }
    for(int i=gid();i<A*(T/2);i+=stride()){
        int b=i/(T/2),t=i%(T/2),j=b*T+t;
        int g=x.read_gap(b,t,t);
        E w=r.intercept[j]+r.slope[j]*a.values[j];
        bool is_leader;
        w=warp_coalesce_leader(g,w,is_leader);
        if(is_leader){
            if(use_smem&&unsigned(g)<512u)smem_put(slo,shi,sc,g,w);
            else bin.put(g,w);
        }
    }
    if(use_smem){
        __syncthreads();
        for(int i=threadIdx.x;i<512;i+=256){
            if(slo[i]|shi[i]|sc[i]){
                E v{reduce({slo[i],U32(sc[i])}),reduce({shi[i],sc[i]>>32})};
                bin.put(i,v);
            }
        }
    }
}
G void pack_hist(Test a,Model m,WeightedBins bin,E* hist,S* raw,E* sums_out){
    E total{};
    for(int i=gid();i<CELLS;i+=stride()){
        E v=bin.at(i);hist[i]=v;
        addto(total,v*a.label(m,i));
        int start=(i/DICT)*8*DICT+i%DICT;
        #pragma unroll
        for(int j=0;j<8;j++)
            raw[start+j*DICT]=S(int(W((j<4?v.c0:v.c1)>>(16*(j%4))))-32768);
    }
    total=all(total);
    if(!threadIdx.x)sums_out[blockIdx.x]=total;
}
inline E* bind_table(Program& p,Test a,const device::Stack& late,bool single,Rows r){
    auto hist=p.a.get<E>(CELLS);
    Scope tmp(p.a);
    auto s=p.s;
    WeightedBins bin{empty(p,CELLS,single)};
    prepare_weights<<<blocks(A*T),256,0,s>>>(r,a);
    int hgrid=single?32768:1024;
    ff_hist<<<hgrid,256,0,s>>>(p.x,a,bin,r);
    att_hist<<<hgrid,256,0,s>>>(p.x,a,bin,r);
    auto sums_out=p.a.get<E>(32768);
    pack_hist<<<32768,256,0,s>>>(a,p.model,bin,hist,static_cast<S*>(late.source),sums_out);
    late.commit(s);
    copy(p,p.emit(16),reinterpret_cast<const E*>(late.image.public_payload),16);
    p.total<1>(p.emit(),sums_out,32768);
    return hist;
}

enum Kind{Gate,Triangle,Diagonal};
struct Piece {
    Kind kind;
    int start,used,step,n,offset;
    const E *point{},*g{},*w{},*mix{};
};
inline std::array<Piece,7> pieces(){
    return {Piece{Gate,0,512,M,512*M,0},Piece{Gate,512,172,M,512*M,0},
            Piece{Triangle,0,340,M,512*M,172*M},Piece{Triangle,340,512,M,512*M,0},
            Piece{Triangle,852,256,M,256*M,0},Piece{Triangle,1108,44,M,64*M,0},
            Piece{Diagonal,0,A,T/2,64*M,44*M}};
}
struct Column {
    int high{},start{};
    const E *r{},*alpha{},*unit{},*point{},*g{},*rho{};
};
G void column_tags(E* a,const E* values,const E* r,Mail* mail){
    int i=threadIdx.x;
    E v{};
    #pragma unroll
    for(int j=1;j>=0;j--){
        E y{};
        #pragma unroll
        for(int k=3;k>=0;k--)y=times(y,65536)+values[8*i+4*j+k]+num(32768);
        v=MARK*v+y;
    }
    a[i]=neg(v);
    if(!i){
        E theta=chi(r,BITS,DICT-1);
        a[DB]=zero(theta)?E{}:ONE;
        a[DB+1]=zero(theta)?ONE:reciprocal(theta,&mail->err);
    }
}
// I0749. d + t w interpolates directly into the remaining linear tests.
struct Marked {
    E *heap;
    const E *pole;
    int n;
    D E* weights()const{return heap+2*n;}
    D int2* keys()const{return reinterpret_cast<int2*>(heap+3*n);}
    D E* products()const{return heap+3*n+n/2;}
    D void put(int i,int g,int m,E w,bool structured)const{
        E d=*pole-E{mod(I(g)),U(m)};
        // Every piece is warp aligned and no pair straddles a mark.
        weights()[i]=w;keys()[i]=make_int2(g,m);
        E v=down(w,1),other=down(d,1);
        if(!(i&1)){
            heap[n+i]=w*other+d*v;
            heap[n+i+1]=d*other;
            if(!structured)products()[i/2]=w*v;
        }
    }
    D E mixed(int i,E t)const{
        int2 k=keys()[i];
        return *pole-E{mod(I(k.x)),U(k.y)}+t*weights()[i];
    }
};
G void cross_sum(Marked a,Suffix eq,E* out,int m,int lo,int hi){
    E v[2]{};
    for(int i=eq.start();i<eq.end(m);i+=eq.step()){
        if(i>=lo&&i<hi)continue;
        auto w=eq.at(i);
        addto(v[0],w*a.products()[2*i]);addto(v[1],w*a.products()[2*i+1]);
    }
    __shared__ E tmp[2];
    sums(v,tmp);
    if(!threadIdx.x){
        out[2*blockIdx.x]=eq.finish(tmp[0]);out[2*blockIdx.x+1]=eq.finish(tmp[1]);
    }
}
G void dual_scalar(Marked a,Suffix eq,const E* tag,E* out,int m){
    E sum{},t=*tag;
    int b=lane()&1;
    for(int i=eq.start();i<eq.end(m);i+=eq.step()){
        E d[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=4*(i-b+j)+b;
            E x=a.mixed(k,t),y=a.mixed(k+2,t);
            a.heap[a.n+k]=x;a.heap[a.n+k+2]=y;
            d[j]=y-x;
        }
        addto(sum,eq.at(i)*((b?d[1]:d[0])*swap_one(b?d[0]:d[1])));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
struct Triple{
    E k,m,p;
    D Triple operator+(Triple y)const{return {k+y.k,m+y.m,p+y.p};}
    D Triple operator-(Triple y)const{return {k-y.k,m-y.m,p-y.p};}
    D E at(E a,E b)const{return a*(a*k+b*m)+b*b*p;}
};
// F5570–F5572. For fixed parity p, one block builds both directional
// scans for all 512 upper rows and accounts for each split separately.
G void row_cross(E* dst,Piece part,Rows rows,Test a,const E* unit,
                 const E* keys,const E* time,const E* heads){
    int laneid=threadIdx.x,p=blockIdx.y,b=part.start+blockIdx.x;
    auto v=a.values+T*b;
    auto q=rows.intercept+T*b;
    auto r=rows.slope+T*b;
    using Scan=cub::BlockScan<Triple,256,cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ Triple table[2][257];
    auto weight=keys[laneid];
    int i=4*laneid+2*p;
    #pragma unroll
    for(int rev=0;rev<2;rev++){
        E x=v[rev?T-1-i:i],y=v[rev?T-2-i:i+1];
        Triple u{weight,weight*(x+y),weight*x*y},z{};
        Scan(temp).InclusiveSum(u,z);
        table[rev][laneid+1]=z;
        if(!laneid)table[rev][0]={};
        __syncthreads();
    }
    E total{};
    #pragma unroll
    for(int j=0;j<2;j++){
        int t=T/2+2*laneid+j,h=T-1-t;
        int upper=((t+1)/2+1-p)/2,drop=(t/2+2-p)/2;
        auto x=table[0][upper].at(q[t],r[t]);
        auto y=(table[1][256]-table[1][drop]).at(q[h],r[h]);
        if(!j&&((t/2)&1)==p)
            addto(x,keys[t/4]*(q[t]+r[t]*v[t])*(q[h]+r[h]*v[h-1]));
        addto(total,time[t-T/2]*(x+y));
    }
    total=all(total);
    if(!laneid)dst[2*blockIdx.x+p]=zero(*unit)?E{}:total*heads[part.offset/M+blockIdx.x];
}
inline E* last_scalar(Program& p,Marked a,const E* point,Piece* begin,Piece* finish,
                     Rows rows,Test test,const E* unit,const E*& tag){
    Scope tmp(p.a);
    int d=bits(a.n)-1,lo=d/2,hi=d-lo,m=a.n/4,grid=blocks(m);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi));
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    Suffix suffix{eq+(1<<(lo-1)),eq+(2<<lo)+(1<<hi),lo-1};
    suffix.tile(m,grid);
    auto part=p.a.get<E>(2*(grid+512));
    int l=0,h=0,more=0;
    for(auto v=begin;v<finish;v++)if(v->kind==Triangle){
        need(!more&&v->used<=512,"triangle count");
        l=v->offset/4;h=l+v->used*M/4;more=v->used;
        auto keys=p.eq(point+1,8),time=p.eq(point+9,9),heads=p.eq(point+18,d-18);
        row_cross<<<dim3(more,2),256,0,p.s>>>(part+2*grid,*v,rows,test,unit,keys,time,heads);
    }
    cross_sum<<<grid,256,0,p.s>>>(a,suffix,part,m,l,h);
    p.total<2>(p.emit(2),part,grid+more);
    tag=p.draw();
    auto r=p.coins+p.nc;
    need(m>=256,"paired leaves");
    dual_scalar<<<grid,256,0,p.s>>>(a,suffix,tag,part,m);
    first(p,part,grid);
    auto v=continue_layer<1>(p,a.heap+a.n,part,d,point,eq,nullptr);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(d+1);
    prepend<<<1,32,0,p.s>>>(next,r,d);
    return next;
}
G void weight_tag(E* v,const E* g,const E* t,const E* unit){*v=zero(*unit)?E{}:neg(*g* *t);}
G void cache_column(Marked out,Test a,Column col,const E* eq){
    for(int i=gid();i<CELLS;i+=stride()){
        E w=col.alpha[i/DICT]*col.unit[1]*eq[i%DICT];
        out.put(i+col.start*DICT,i<GAP?i:a.keys.gate(i),i<GAP,w,false);
    }
}
G void empty_sites(Marked out,int start,int end){
    for(int i=start+gid();i<end;i+=stride())out.put(i,0,0,E{},false);
}
// Only the current slab survives past the histogram. Recreate its
// row-affine weights and put the first fraction directly into the heap.
template<Kind KindId>
G void local_sites(Trace x,Test a,Rows r,Piece part,Marked leaf,const E* unit){
    for(int i=gid();i<part.used*part.step;i+=stride()){
        int k,t,b,g; E w;
        if constexpr(KindId==Gate){
            b=part.start+i/M;t=i%M/K;k=i%K;
            int j=part.start*M+i;
            g=x.gate[j];
            w=ONE+r.gate[b*T+t]*times(a.down[b*K+k],x.up[j]);
        }else{
            if constexpr(KindId==Triangle){
                b=part.start+i/M;t=i%M/T+T/2;k=i%T;
                if(k>t){k=T-1-k;t=T-1-t;}
            }else{
                b=part.start+i/(T/2);k=t=i%(T/2);
            }
            int j=b*T+t;
            g=x.read_gap(b,t,k);
            w=r.intercept[j]+r.slope[j]*a.values[b*T+k];
        }
        if(zero(*unit))w={};
        int j=part.offset+i;
        constexpr int mark=KindId!=Gate;
        leaf.put(j,g,mark,w,KindId==Triangle);
    }
}
enum SlabKind { SlabGate, SlabTriangle, SlabMixed };
struct SlabSpec {
    Piece p0,p1;
    int count;
    Trace x;
    Test a;
    Rows rows;
    const E *unit,*pole;
    int n;
    D void site_gate(const Piece& m,int i,int& g,E& w)const{
        int b=m.start+i/M,t=i%M/K,k=i%K;
        int j=m.start*M+i;
        g=x.gate[j];
        w=zero(*unit)?E{}:ONE+rows.gate[b*T+t]*times(a.down[b*K+k],x.up[j]);
    }
    D void site_tri(const Piece& m,int i,int& g,E& w)const{
        int b=m.start+i/M,t=i%M/T+T/2,k=i%T;
        if(k>t){k=T-1-k;t=T-1-t;}
        int j=b*T+t;
        g=x.read_gap(b,t,k);
        w=zero(*unit)?E{}:rows.intercept[j]+rows.slope[j]*a.values[b*T+k];
    }
    D void site(int idx,int& g,int& mark,E& w)const{
        const Piece& m=(count==2&&idx>=p1.offset)?p1:p0;
        int i=idx-m.offset;
        if(m.kind==Gate){site_gate(m,i,g,w);mark=0;}
        else{site_tri(m,i,g,w);mark=1;}
    }
    template<SlabKind SK> D void leaf_pair_k(int pair_idx,E& num_out,E& den_out)const{
        E pl=*pole;
        bool z_u=zero(*unit);
        int idx=2*pair_idx;
        if constexpr(SK==SlabGate){
            int b=p0.start+idx/M,t=idx%M/K,k=idx%K;
            int j=p0.start*M+idx;
            int2 g2=*reinterpret_cast<const int2*>(x.gate+j);
            int2 u2=*reinterpret_cast<const int2*>(x.up+j);
            E w0{},w1{};
            if(!z_u){
                E rg=rows.gate[b*T+t];
                w0=ONE+rg*times(a.down[b*K+k],u2.x);
                w1=ONE+rg*times(a.down[b*K+k+1],u2.y);
            }
            E d0{sub(pl.c0,mod(I(g2.x))),pl.c1},d1{sub(pl.c0,mod(I(g2.y))),pl.c1};
            num_out=w0*d1+d0*w1;
            den_out=d0*d1;
        }else if constexpr(SK==SlabTriangle){
            int b=p0.start+idx/M,t0=idx%M/T+T/2,k0=idx%T;
            int g0,g1; E w0{},w1{};
            if(k0+1<=t0||k0>t0){
                int t=k0>t0?T-1-t0:t0;
                int ka=k0>t0?T-1-k0:k0;
                int kb=k0>t0?T-2-k0:k0+1;
                g0=x.read_gap(b,t,ka);g1=x.read_gap(b,t,kb);
                if(!z_u){
                    int j=b*T+t;
                    E ic=rows.intercept[j],sl=rows.slope[j];
                    w0=ic+sl*a.values[b*T+ka];
                    w1=ic+sl*a.values[b*T+kb];
                }
            }else{
                site_tri(p0,idx,g0,w0);site_tri(p0,idx+1,g1,w1);
            }
            E d0{sub(pl.c0,U(g0)),sub(pl.c1,1u)},d1{sub(pl.c0,U(g1)),sub(pl.c1,1u)};
            num_out=w0*d1+d0*w1;
            den_out=d0*d1;
        }else{
            const Piece& m=(count==2&&idx>=p1.offset)?p1:p0;
            int i=idx-m.offset;
            if(m.kind==Gate){
                int b=m.start+i/M,t=i%M/K,k=i%K,j=m.start*M+i;
                int2 g2=*reinterpret_cast<const int2*>(x.gate+j);
                int2 u2=*reinterpret_cast<const int2*>(x.up+j);
                E w0{},w1{};
                if(!z_u){
                    E rg=rows.gate[b*T+t];
                    w0=ONE+rg*times(a.down[b*K+k],u2.x);
                    w1=ONE+rg*times(a.down[b*K+k+1],u2.y);
                }
                E d0{sub(pl.c0,mod(I(g2.x))),pl.c1},d1{sub(pl.c0,mod(I(g2.y))),pl.c1};
                num_out=w0*d1+d0*w1;den_out=d0*d1;
            }else{
                int b=m.start+i/M,t0=i%M/T+T/2,k0=i%T;
                int g0,g1; E w0{},w1{};
                if(k0+1<=t0||k0>t0){
                    int t=k0>t0?T-1-t0:t0;
                    int ka=k0>t0?T-1-k0:k0,kb=k0>t0?T-2-k0:k0+1;
                    g0=x.read_gap(b,t,ka);g1=x.read_gap(b,t,kb);
                    if(!z_u){
                        int j=b*T+t;
                        E ic=rows.intercept[j],sl=rows.slope[j];
                        w0=ic+sl*a.values[b*T+ka];w1=ic+sl*a.values[b*T+kb];
                    }
                }else{
                    site_tri(m,i,g0,w0);site_tri(m,i+1,g1,w1);
                }
                E d0{sub(pl.c0,U(g0)),sub(pl.c1,1u)},d1{sub(pl.c0,U(g1)),sub(pl.c1,1u)};
                num_out=w0*d1+d0*w1;den_out=d0*d1;
            }
        }
    }
    template<SlabKind SK> D E mixed_k(int idx,E t)const{
        int g; E w;
        if constexpr(SK==SlabGate){
            site_gate(p0,idx,g,w);
            return E{sub(pole->c0,mod(I(g))),pole->c1}+t*w;
        }else if constexpr(SK==SlabTriangle){
            site_tri(p0,idx,g,w);
            return E{sub(pole->c0,U(g)),sub(pole->c1,1u)}+t*w;
        }else{
            int mk;
            site(idx,g,mk,w);
            return *pole-E{mod(I(g)),U(mk)}+t*w;
        }
    }
    // Algebraic cancellation for mixed(idx+2, t) - mixed(idx, t): pole and mark cancel!
    template<SlabKind SK> D E mixed_diff_k(int idx,E t)const{
        bool z_u=zero(*unit);
        auto do_gate=[&](const Piece& m,int i){
            int b=m.start+i/M,tm=i%M/K,k=i%K,j=m.start*M+i;
            int g0=x.gate[j],g2=x.gate[j+2];
            E dg=num(I(g0)-I(g2));
            if(z_u)return dg;
            E dw=rows.gate[b*T+tm]*(times(a.down[b*K+k+2],x.up[j+2])-times(a.down[b*K+k],x.up[j]));
            return dg+t*dw;
        };
        auto do_tri=[&](const Piece& m,int i){
            int b=m.start+i/M,t0=i%M/T+T/2,k0=i%T;
            if(k0+2<=t0||k0>t0){
                int tm=k0>t0?T-1-t0:t0;
                int ka=k0>t0?T-1-k0:k0,kb=k0>t0?T-3-k0:k0+2;
                int g0=x.read_gap(b,tm,ka),g2=x.read_gap(b,tm,kb);
                E dg=num(I(g0)-I(g2));
                if(z_u)return dg;
                E dw=rows.slope[b*T+tm]*(a.values[b*T+kb]-a.values[b*T+ka]);
                return dg+t*dw;
            }
            int g0,g2; E w0,w2;
            site_tri(m,i,g0,w0);site_tri(m,i+2,g2,w2);
            return num(I(g0)-I(g2))+t*(w2-w0);
        };
        if constexpr(SK==SlabGate)return do_gate(p0,idx);
        else if constexpr(SK==SlabTriangle)return do_tri(p0,idx);
        else{
            const Piece& m=(count==2&&idx>=p1.offset)?p1:p0;
            int i=idx-m.offset;
            return m.kind==Gate?do_gate(m,i):do_tri(m,i);
        }
    }
};
template<SlabKind SK>
G void slab_build_top(E* dst,SlabSpec s,int count){
    for(int k=gid();k<count;k+=stride()){
        E n0,d0,n1,d1;
        s.leaf_pair_k<SK>(2*k,n0,d0);
        s.leaf_pair_k<SK>(2*k+1,n1,d1);
        dst[2*k]=n0*d1+d0*n1;
        dst[2*k+1]=d0*d1;
    }
}
template<SlabKind SK>
G void dual_first_slab(E* out,SlabSpec s,int n,const E* mix,Suffix eq){
    E sum{},t=*mix;
    int b=lane()&1;
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E n0,d0,n2,d2;
        s.leaf_pair_k<SK>(4*i+b,n0,d0);
        s.leaf_pair_k<SK>(4*i+2+b,n2,d2);
        E dn=n2-n0,dd=d2-d0;
        E other_d=swap_one(dd);
        E u=b?other_d:dn;
        E w=b?(dn+t*dd):other_d;
        addto(sum,eq.at(i)*(u*w));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
template<SlabKind SK>
G void dual_next_slab(E* dst,E* part,SlabSpec s,int n,const E* coin,const E* x,Suffix eq,const E* tag){
    int b=lane()&1;
    E sums2[2]{},r=*coin,t=*tag;
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2],c[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            E n0,d0,n2,d2;
            s.leaf_pair_k<SK>(4*k+b,n0,d0);
            s.leaf_pair_k<SK>(4*k+2+b,n2,d2);
            E fn=fold(n0,n2,r),fd=fold(d0,d2,r);
            E other_d=swap_one(fd);
            a[j]=b?other_d:fn;
            c[j]=b?(fn+t*fd):other_d;
            dst[4*k+b]=a[j];
            dst[4*k+3-b]=c[j];
        }
        E w=eq.at(i),u=right?a[1]:a[0],d=a[1]-a[0];
        addto(sums2[0],w*(u*(right?c[1]:c[0])));
        addto(sums2[1],w*(d*(c[1]-c[0])));
    }
    __shared__ E reduced[2];
    sums(sums2,reduced);
    if(!threadIdx.x){
        part[2*blockIdx.x]=eq.finish(reduced[0]);
        part[2*blockIdx.x+1]=eq.finish(reduced[1]);
    }
}
G void cross_sum_slab(SlabSpec s,Suffix eq,E* out,int m,int lo,int hi){
    E v[2]{};
    bool z_u=zero(*s.unit);
    for(int i=eq.start();i<eq.end(m);i+=eq.step()){
        if(i>=lo&&i<hi)continue;
        if(z_u)continue;
        int idx=4*i;
        int b=s.p0.start+idx/M,t=idx%M/K,k=idx%K,j=s.p0.start*M+idx;
        int4 u4=*reinterpret_cast<const int4*>(s.x.up+j);
        E rg=s.rows.gate[b*T+t];
        E w0=ONE+rg*times(s.a.down[b*K+k],u4.x);
        E w1=ONE+rg*times(s.a.down[b*K+k+1],u4.y);
        E w2=ONE+rg*times(s.a.down[b*K+k+2],u4.z);
        E w3=ONE+rg*times(s.a.down[b*K+k+3],u4.w);
        auto ew=eq.at(i);
        addto(v[0],ew*(w0*w1));addto(v[1],ew*(w2*w3));
    }
    __shared__ E tmp[2];
    sums(v,tmp);
    if(!threadIdx.x){
        out[2*blockIdx.x]=eq.finish(tmp[0]);out[2*blockIdx.x+1]=eq.finish(tmp[1]);
    }
}
template<SlabKind SK>
G void dual_scalar_slab_r0(SlabSpec s,Suffix eq,const E* tag,E* out,int m){
    E sum{},t=*tag;
    int b=lane()&1;
    for(int i=eq.start();i<eq.end(m);i+=eq.step()){
        E d[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=4*(i-b+j)+b;
            d[j]=s.mixed_diff_k<SK>(k,t);
        }
        addto(sum,eq.at(i)*((b?d[1]:d[0])*swap_one(b?d[0]:d[1])));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
template<SlabKind SK>
G void dual_scalar_slab_r1(E* dst,E* part,SlabSpec s,int n,const E* tag,const E* coin,const E* x,Suffix eq){
    int b=lane()&1;
    E sums2[2]{},t=*tag,r=*coin;
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            a[j]=fold(s.mixed_k<SK>(4*k+b,t),s.mixed_k<SK>(4*k+2+b,t),r);
            dst[2*k+b]=a[j];
        }
        E w=eq.at(i),u=right?a[1]:a[0],d=a[1]-a[0];
        E other=swap_one(b?u:d);
        addto(sums2[0],w*((b?d:u)*other));
    }
    if(b){sums2[1]=sums2[0];sums2[0]={};}
    __shared__ E reduced[2];
    sums(sums2,reduced);
    if(!threadIdx.x){
        part[2*blockIdx.x]=eq.finish(reduced[0]);
        part[2*blockIdx.x+1]=eq.finish(reduced[1]);
    }
}
template<SlabKind SK>
inline E* descend_last_slab(Program& p,E* heap,SlabSpec spec,const E* point,int n_layer,const E* tag){
    Scope tmp(p.a);
    auto r=p.coins+p.nc;
    int lo=n_layer/2,hi=n_layer-lo,m0=1<<(n_layer-1),g0=blocks(m0);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi)),upper=eq+(2<<lo);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(2*32768);
    Suffix s0{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
    s0.tile(m0,g0);
    dual_first_slab<SK><<<g0,256,0,p.s>>>(part,spec,m0,tag,s0);
    first(p,part,g0);
    int m1=1<<(n_layer-2),g1=blocks(m1);
    Suffix s1{eq+(1<<(lo-2)),upper+(1<<hi),lo-2};
    s1.tile(m1,g1);
    auto v=heap+spec.n/2;
    dual_next_slab<SK><<<g1,256,0,p.s>>>(v,part,spec,m1,p.draw(),point+1,s1,tag);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,g1);
    v=continue_layer<2>(p,v,part,n_layer,point,eq,tag,nullptr,{},2);
    copy(p,p.emit(4),v,4);
    p.draw();
    auto next=p.grab(n_layer+1);
    prepend<<<1,32,0,p.s>>>(next,r,n_layer);
    return next;
}
template<SlabKind SK>
inline E* last_scalar_compact(Program& p,E* heap,SlabSpec spec,const E* point,Piece* begin,Piece* finish,
                              Rows rows,Test test,const E* unit,const E*& tag){
    Scope tmp(p.a);
    int d=bits(spec.n)-1,lo=d/2,hi=d-lo,m=spec.n/4,grid=blocks(m);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi)),upper=eq+(2<<lo);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    Suffix suffix{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
    suffix.tile(m,grid);
    auto part=p.a.get<E>(2*(grid+512));
    int l=0,h=0,more=0;
    for(auto v=begin;v<finish;v++)if(v->kind==Triangle){
        need(!more&&v->used<=512,"triangle count");
        l=v->offset/4;h=l+v->used*M/4;more=v->used;
        auto keys=p.eq(point+1,8),time=p.eq(point+9,9),heads=p.eq(point+18,d-18);
        row_cross<<<dim3(more,2),256,0,p.s>>>(part+2*grid,*v,rows,test,unit,keys,time,heads);
    }
    if constexpr(SK==SlabTriangle){
        // Pure Triangle slab: all elements in [0, m) are covered by row_cross.
        p.total<2>(p.emit(2),part+2*grid,more);
    }else{
        cross_sum_slab<<<grid,256,0,p.s>>>(spec,suffix,part,m,l,h);
        p.total<2>(p.emit(2),part,grid+more);
    }
    tag=p.draw();
    auto r=p.coins+p.nc;
    need(m>=256,"paired leaves");
    dual_scalar_slab_r0<SK><<<grid,256,0,p.s>>>(spec,suffix,tag,part,m);
    first(p,part,grid);
    int m1=m/2,g1=blocks(m1);
    Suffix s1{eq+(1<<(lo-2)),upper+(1<<hi),lo-2};
    s1.tile(m1,g1);
    auto v=heap+spec.n/2;
    dual_scalar_slab_r1<SK><<<g1,256,0,p.s>>>(v,part,spec,m1,tag,p.draw(),point+1,s1);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,g1);
    v=continue_layer<1>(p,v,part,d,point,eq,nullptr,nullptr,{},2);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(d+1);
    prepend<<<1,32,0,p.s>>>(next,r,d);
    return next;
}
template<SlabKind SK>
inline void fraction_compact(Program& p,Test a,Piece* first,Piece* finish,const E* z,
                             Column& col,Rows rows,int n,int depth){
    SlabSpec spec{first[0],finish-first==2?first[1]:first[0],int(finish-first),p.x,a,rows,col.unit,z,n};
    auto heap=p.a.get<E>(n);
    slab_build_top<SK><<<blocks(n/4),256,0,p.s>>>(heap+n/2,spec,n/4);
    for(int i=depth-3;i>=0;i--){
        int m=1<<i;
        ascend<2><<<blocks(m),256,0,p.s>>>(heap+2*m,heap+4*m,m);
    }
    copy(p,p.emit(2),heap+2,2);
    E* point=nullptr;
    for(int i=0;i<depth-2;i++){
        auto tag=p.draw();
        point=descend_layer<2>(p,heap,point,i,tag,true);
    }
    auto ltag=p.draw();
    point=descend_last_slab<SK>(p,heap,spec,point,depth-2,ltag);
    const E* t=nullptr;
    auto x=last_scalar_compact<SK>(p,heap,spec,point,first,finish,rows,a,col.unit,t);
    for(auto m=first;m<finish;m++){m->point=x;m->mix=t;}
}
inline void fraction(Program& p,Test a,Piece* first,Piece* finish,const E* z,
                            Column& col,bool last,int start,Rows rows){
    Scope tmp(p.a);
    int n=first->n,depth=bits(n),end=0;
    for(auto m=first;m<finish;m++){
        need(m->n==n&&m->offset==end,"mixed offset");
        int base=m->kind==Gate?0:m->kind==Triangle?NF*M:(NF+A)*M;
        need(start+end==base+m->start*m->step,"cache order");
        end+=m->step*m->used;
    }
    need(end<=n&&start+n<=RESERVED,"cache size");
    if(!last&&p.low_vram){
        need(end==n && finish-first<=2,"compact slab");
        if(finish-first==1&&first[0].kind==Gate)fraction_compact<SlabGate>(p,a,first,finish,z,col,rows,n,depth);
        else if(finish-first==1&&first[0].kind==Triangle)fraction_compact<SlabTriangle>(p,a,first,finish,z,col,rows,n,depth);
        else fraction_compact<SlabMixed>(p,a,first,finish,z,col,rows,n,depth);
        return;
    }
    auto heap=p.a.get<E>(4*n);
    Marked dst{heap,z,n};
    for(auto m=first;m<finish;m++){
        int grid=blocks(m->step*m->used);
        if(m->kind==Gate)local_sites<Gate><<<grid,256,0,p.s>>>(p.x,a,rows,*m,dst,col.unit);
        else if(m->kind==Triangle)local_sites<Triangle><<<grid,256,0,p.s>>>(p.x,a,rows,*m,dst,col.unit);
        else local_sites<Diagonal><<<grid,256,0,p.s>>>(p.x,a,rows,*m,dst,col.unit);
    }
    if(last){
        need(start+end==LIVES&&start+n==RESERVED,"cache end");
        col.start=(end+DICT-1)/DICT;
        col.high=depth-BITS;
        need((col.start+DB)*DICT<=n,"joined capacity");
        // Keep hole and dictionary launches disjoint. A partial warp
        // would also be invalid for the paired write.
        int limit=col.start*DICT;
        need(!(end%32)&&!((limit+CELLS)%32),"paired pads");
        if(limit>end)empty_sites<<<blocks(limit-end),256,0,p.s>>>(dst,end,limit);
        if(limit+CELLS<n)empty_sites<<<blocks(n-limit-CELLS),256,0,p.s>>>(dst,limit+CELLS,n);
        auto weights=p.eq(col.r,BITS);
        cache_column<<<blocks(CELLS),256,0,p.s>>>(dst,a,col,weights);
    }else need(end==n,"early hole");
    auto point=descend<2>(p,heap,depth,true,true);
    const E* t=nullptr;
    auto x=last_scalar(p,dst,point,first,finish,rows,a,col.unit,t);
    for(auto m=first;m<finish;m++){m->point=x;m->mix=t;}
    if(last)col.point=x;
}
G void table_pairs(E* v,Model m,Test a,const E* hist,const E* z,const E* eta,Mail* mail){
    for(int i=gid();i<CELLS;i+=stride()){
        E key=a.key(i);
        auto den=*z-key;
        v[2*i]=hist[i];v[2*i+1]=a.label(m,i)+*eta*reciprocal(den,&mail->err);
    }
}
G void signed_values(E* y,const void* data,bool narrow,const E* eq,int n,int groups){
    int b=blockIdx.x/groups,i=blockIdx.x%groups;
    E s{};
    for(int j=i*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*groups){
        int k=b*n+j;
        if(narrow)addto(s,times(eq[j],static_cast<const S*>(data)[k]));
        else{
            U v=static_cast<const U*>(data)[k];
            addto(s,times(eq[j],v>modulus/2?I(v-modulus):I(v)));
        }
    }
    s=all(s);
    if(!threadIdx.x)y[blockIdx.x]=s;
}
G void reduce_values(E* y,const E* src,int n){
    E v{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x)addto(v,src[blockIdx.x*n+i]);
    v=all(v);
    if(!threadIdx.x)y[blockIdx.x]=v;
}
inline void signed_eval(Program& p,const void* data,int cols,int depth,const E* point,E* out){
    Scope tmp(p.a);
    int groups=128;
    auto weights=p.eq(point,depth);
    auto partial=p.a.get<E>(cols*groups);
    signed_values<<<cols*groups,256,0,p.s>>>(partial,data,true,weights,1<<depth,groups);
    reduce_values<<<cols,256,0,p.s>>>(out,partial,groups);
}
inline Query dictionary_end_raw(Program& p,Test a,const E* d,const E* z,const void* late_source,Column& col){
    Scope tmp(p.a);
    auto pairs=p.a.get<E>(2*CELLS);
    auto eta=p.draw();
    table_pairs<<<blocks(CELLS),256,0,p.s>>>(pairs,p.model,a,d,z,eta,p.mail);
    auto last=batch<2>(p,pairs,DB,BITS,false);
    auto y=p.emit(8*DB);
    signed_eval(p,late_source,8*DB,BITS,last.point,y);
    auto alpha=p.grab(DB+2);
    column_tags<<<1,32,0,p.s>>>(alpha,y,last.point,p.mail);
    col.r=last.point;col.alpha=alpha;col.unit=alpha+DB;
    return {last.point,y};
}
inline Query dictionary_end(Program& p,Test a,const E* d,const E* z,const device::Stack& late,Column& col){
    return dictionary_end_raw(p,a,d,z,late.source,col);
}

struct Coeff {
    E *gate_time,*gate_beta;
    E *key,*query,*diag,*wq,*wd;
    E *value,*shift,*eta;
    Column column{};
    D E* time(int b)const{return gate_time+b*T;}
};
G void gate_coeff(Test a,Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*K;i+=stride()){
        int b=p.start+i/K,j=i%K;
        E s=chi(p.point+19,dim,p.offset/p.step+i/K);
        E v=s*chi(p.point,9,j);
        o.gate_beta[2*b*K+j]=*p.g*v;
        o.gate_beta[(2*b+1)*K+j]=*p.w*v*(*a.z);
        for(int t=j;t<T;t+=K){
            E u=chi(p.point+9,10,t);
            o.time(2*b)[t]=u;
            o.time(2*b+1)[t]=u*a.ff(b,t);
        }
    }
}
G void triangle_coeff(Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*T;i+=stride()){
        int q=T/2,t=i%T,b=p.start+i/T,k=t<q?q-1-t:t-q;
        int j=b*T+t;
        E s=chi(p.point+2*10-1,dim,p.offset/p.step+i/T);
        E m=s*chi(p.point+10,10-1,k);
        o.key[j]=chi(p.point,10,t);
        o.query[j]=neg(*p.g*m);
        o.wq[j]=*p.w*m;
    }
}
G void diagonal_coeff(Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*T;i+=stride()){
        int t=i%T,b=p.start+i/T;
        int j=b*T+t;
        E s=chi(p.point+10-1,dim,p.offset/p.step+i/T);
        E m=t<T/2?s*chi(p.point,10-1,t):E{};
        o.diag[j]=neg(*p.g*m);
        o.wd[j]=*p.w*m;
    }
}
G void discharge(Test a,Coeff o,const E* eta){
    int head=gid();
    if(head>=A)return;
    E k=*eta*(*a.z)*(*a.z);
    if(!head)*o.eta=k;
    int i=head*T;
    E hi{},lo{},prefix=ONE,reverse{};
    for(int t=T-1;t>=0;t--){
        E u=a.att(head,t),s=u*o.wq[i+t],tail;
        if(t>=T/2){
            addto(hi,s);
            tail=hi*o.key[i+t];
        }else{
            tail=hi*o.key[i+t]+lo*o.key[i+T-1-t]+u*o.wd[i+t];
            addto(lo,s);
        }
        // Query and diag already include the negation for causal products.
        E key=o.query[i+t],w=o.wq[i+t];
        if(t>=T/2){
            key=key*prefix;w=w*prefix;
            prefix=prefix-o.key[i+t];
            addto(reverse,o.key[i+t]);
        }else{
            reverse=reverse-o.key[i+T-1-t];
            key=key*reverse+o.diag[i+t];w=w*reverse+o.wd[i+t];
        }
        o.shift[i+t]=neg(key);
        o.value[i+t]=*a.z*(tail-u*w)-times(k*u,MASS);
    }
}
inline Coeff lookup(Program& p,Test& a,const device::Stack& late,bool single,Query& query){
    auto s=p.s;
    auto v=pieces(); Column col{};
    other(p,a);
    {
        Scope tmp(p.a);
        Rows rows{p.a.get<E>(NF*T),p.a.get<E>(A*T),p.a.get<E>(A*T)};
        auto table=bind_table(p,a,late,single,rows);
        auto poles=price<22>(p);
        query=dictionary_end(p,a,table,poles,late,col);
        int start=0;
        for(size_t i=0,j;i<v.size();i=j){
            j=i+1;
            while(j<v.size()&&v[j].offset)j++;
            fraction(p,a,v.data()+i,v.data()+j,poles,col,j==v.size(),start,rows);
            start+=v[i].n;
        }
    }
    auto g=[&](){return p.a.get<E>(A*T);};
    Coeff o{p.a.get<E>(2*NF*T),p.a.get<E>(2*NF*K),g(),g(),g(),g(),g(),g(),g(),p.a.get<E>(1)};
    E *gTag{},*wTag{};
    for(auto& t:v){
        if(!t.offset){
            gTag=p.draw();wTag=p.grab();
            weight_tag<<<1,1,0,s>>>(wTag,gTag,t.mix,col.unit);
        }
        t.g=gTag;t.w=wTag;
        int d=bits(t.n/t.step);
        if(t.kind==Gate)gate_coeff<<<blocks(t.used*K),256,0,s>>>(a,t,o,d);
        if(t.kind==Triangle)triangle_coeff<<<blocks(t.used*T),256,0,s>>>(t,o,d);
        if(t.kind==Diagonal)diagonal_coeff<<<blocks(t.used*T),256,0,s>>>(t,o,d);
    }
    col.g=gTag;col.rho=p.draw();o.column=col;
    auto eta=p.draw();
    discharge<<<blocks(A),256,0,s>>>(a,o,eta);
    GPU(cudaGetLastError());
    return o;
}
} // namespace q4
