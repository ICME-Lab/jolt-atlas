#pragma once
#include "lead.cuh"

namespace q4 {
G void move_fields(E* dst,const E* src,int n){
    for(int i=gid();i<n;i+=stride())dst[i]=src[i];
}
inline void copy(Program& p,E* dst,const E* src,int n){
    move_fields<<<blocks(n),256,0,p.s>>>(dst,src,n);
}
template<int C> G void pairs(E* dst,const E* table,int n,const E* r){
    for(int i=gid();i<n;i+=stride()){
        auto q=table+2*C*i;
        #pragma unroll
        for(int j=0;j<C;j++)dst[C*i+j]=fold(q[j],q[C+j],*r);
    }
}
template<int C> G void product_message(E* dst,const E* table,int n){
    E v[C]{};
    for(int i=gid();i<n;i+=stride()){
        auto a=table+2*C*i,b=a+C;
        E x=a[0]*a[1],z=(b[0]-a[0])*(b[1]-a[1]);
        if constexpr(C==2){
            addto(v[0],x);addto(v[1],z);
        }else{
            E d=b[2]-a[2],y=b[0]*b[1]-x-z;
            addto(v[0],x*a[2]);addto(v[1],z*a[2]+y*d);addto(v[2],z*d);
        }
    }
    sums(v,dst+C*blockIdx.x);
}
template<int C> G void fold_and_message(E* dst,E* partial,const E* table,int m,const E* r){
    E v[C]{};
    E c=*r;
    for(int i=gid();i<m;i+=stride()){
        auto q=table+4*C*i;
        E a[C],b[C];
        #pragma unroll
        for(int j=0;j<C;j++){
            a[j]=fold(q[j],q[C+j],c);
            b[j]=fold(q[2*C+j],q[3*C+j],c);
            dst[2*C*i+j]=a[j];
            dst[2*C*i+C+j]=b[j];
        }
        E x=a[0]*a[1],z=(b[0]-a[0])*(b[1]-a[1]);
        if constexpr(C==2){
            addto(v[0],x);addto(v[1],z);
        }else{
            E d=b[2]-a[2],y=b[0]*b[1]-x-z;
            addto(v[0],x*a[2]);addto(v[1],z*a[2]+y*d);addto(v[2],z*d);
        }
    }
    sums(v,partial+C*blockIdx.x);
}
struct Last {E *point,*values;};
// Every rectangular column has the same number of variables. Hence no
// adjacent pair crosses a column boundary until the last round is over.
template<int C> Last batch(Program& p,E* data,int cols,int bits,bool send=true,E* scratch=nullptr){
    Scope temp(p.a);
    int n=cols<<bits;
    E* buf=scratch?scratch:p.a.get<E>(size_t(n/2)*C);
    E* partial=p.a.get<E>(32768*C);
    E* point=p.coins+p.nc;
    if(n>cols){
        auto out=p.emit(C);
        int grid=blocks(n/2);
        product_message<C><<<grid,256,0,p.s>>>(grid==1?out:partial,data,n/2);
        if(grid>1)p.total<C>(out,partial,grid);
        auto coin=p.draw();
        while(n/2>cols){
            int m=n/4;
            int fgrid=blocks(m);
            auto next_out=p.emit(C);
            fold_and_message<C><<<fgrid,256,0,p.s>>>(buf,fgrid==1?next_out:partial,data,m,coin);
            if(fgrid>1)p.total<C>(next_out,partial,fgrid);
            coin=p.draw();
            std::swap(buf,data);
            n/=2;
        }
        pairs<C><<<blocks(n/2),256,0,p.s>>>(buf,data,n/2,coin);
        std::swap(buf,data);
    }
    E* last=send?p.emit(cols*C):nullptr;
    if(send)copy(p,last,data,cols*C);
    return {point,last};
}

// The two forms of tree nodes are ordinary products and sums of two
// fractions whose denominator is left unexpanded.
template<int C> G void ascend(E* out,const E* x,int count){
    for(int i=gid();i<count;i+=stride()){
        auto q=x+2*C*i;
        if constexpr(C==1)out[i]=q[0]*q[1];
        else{
            out[2*i]=q[0]*q[3]+q[1]*q[2];
            out[2*i+1]=q[1]*q[3];
        }
    }
}
template<int C> D E merge_pair(const E* a,E tag){
    if constexpr(C==1)return a[0]*a[1];
    else return a[0]*a[3]+a[1]*(a[2]+tag*a[3]);
}
struct Suffix{
    const E* low;
    const E* high;
    int bits;
    // For large layers one block stays within a row of the lower
    // equality table. The upper factor is applied once after reduction.
    int span{};
    void tile(int n,int grid){
        if(high&&bits>=8&&n>=256&&n/grid<=(1<<bits)){
            span=n/grid;need(!(n%grid)&&!(span%256)&&!((1<<bits)%span),"unaligned reduction");
        }
    }
    D int start()const{return span?blockIdx.x*span+threadIdx.x:gid();}
    D int end(int n)const{return span?(blockIdx.x+1)*span:n;}
    D int step()const{return span?blockDim.x:stride();}
    D E finish(E v)const{return span?v*high[blockIdx.x*span>>bits]:v;}
    D E at(int i)const{
        if(!high)return low[i];
        E x=low[i&((1<<bits)-1)];
        return span?x:x*high[i>>bits];
    }
};
// F4365-F4368. The reader reconstructs the claim from the selected
// endpoint. No device prefix, inverse or running claim is required.
// All suffixes of one half fit in fewer than twice its full table.
// Index from the end of the half, with entry 1 for the empty suffix.
G void suffixes(E* buf,const E* point,int lo,int hi){
    int n=2<<lo;
    for(int i=gid();i<n+(2<<hi);i+=stride()){
        bool upper=i>=n;
        int j=i-(upper?n:0);
        if(!j)continue;
        int b=31-__clz(j);
        buf[i]=chi(point+(upper?lo+hi:lo)-b,b,j);
    }
}
// The first curvature is independent of the old two endpoints.
template<int C> G void first_difference(E* out,const E* v,int n,const E* mix,Suffix eq){
    E sum{},tag=C==2?*mix:E{};
    for(int i=eq.start();i<eq.end(n);i+=eq.step()){
        auto l=v+4*C*i,r=l+2*C;
        E d[2*C];
        #pragma unroll
        for(int j=0;j<2*C;j++)d[j]=r[j]-l[j];
        addto(sum,eq.at(i)*merge_pair<C>(d,tag));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
// F4369 and F4371. The two ends are known even at the first count layer.
inline void first(Program& p,E* part,int grid){
    p.total<1>(p.emit(),part,grid);
}
// Absolute position relative to the first vocabulary slot. All source
// groups of eight words are aligned within a single marked or ordinary tile.
struct WordSlice {
    const W* low;
    const B* high;
    int start,count,abs_pos;
    bool shifted;
    D bool marked(int i)const{return unsigned(start+i)<unsigned(count);}
    D WordSlice operator+(int i)const{return {low+i,high,start+i,count,abs_pos+i,shifted};}
    D I operator[](int i)const{
        if(shifted){
            int pos=abs_pos+i;
            if(pos>=CNT*M&&pos<BAND*M)return 0;
            return int(W(low[i]^0x8000u));
        }
        return low[i]+(marked(i)?int(high[start+i])<<16:0);
    }
    D E pole(E z,int i)const{return marked(i)?z-MARK:z;}
    D void load4(I (&w)[4])const{
        if(shifted){
            if(abs_pos>=CNT*M&&abs_pos<BAND*M){
                #pragma unroll
                for(int i=0;i<4;i++)w[i]=0;
                return;
            }
            uint2 v=*reinterpret_cast<const uint2*>(low);
            unsigned q0=v.x^0x80008000u,q1=v.y^0x80008000u;
            w[0]=I(q0&65535u);w[1]=I(q0>>16);w[2]=I(q1&65535u);w[3]=I(q1>>16);
        }else{
            uint2 v=*reinterpret_cast<const uint2*>(low);
            if(marked(0)){
                unsigned hb=*reinterpret_cast<const unsigned*>(high+start);
                w[0]=I((v.x&65535u)|((hb&255u)<<16));
                w[1]=I((v.x>>16)|(((hb>>8)&255u)<<16));
                w[2]=I((v.y&65535u)|(((hb>>16)&255u)<<16));
                w[3]=I((v.y>>16)|((hb>>24)<<16));
            }else{
                w[0]=I(v.x&65535u);w[1]=I(v.x>>16);w[2]=I(v.y&65535u);w[3]=I(v.y>>16);
            }
        }
    }
    D void load8(I (&w)[8])const{
        if(shifted){
            if(abs_pos>=CNT*M&&abs_pos<BAND*M){
                #pragma unroll
                for(int i=0;i<8;i++)w[i]=0;
                return;
            }
            uint4 v=*reinterpret_cast<const uint4*>(low);
            unsigned q[4]={v.x^0x80008000u,v.y^0x80008000u,v.z^0x80008000u,v.w^0x80008000u};
            #pragma unroll
            for(int i=0;i<4;i++){w[2*i]=I(q[i]&65535u);w[2*i+1]=I(q[i]>>16);}
        }else{
            uint4 v=*reinterpret_cast<const uint4*>(low);
            unsigned q[4]={v.x,v.y,v.z,v.w};
            if(marked(0)){
                uint2 h=*reinterpret_cast<const uint2*>(high+start);
                unsigned hb[2]={h.x,h.y};
                #pragma unroll
                for(int i=0;i<4;i++){
                    unsigned b0=(hb[i>>1]>>((i&1)*16))&255u;
                    unsigned b1=(hb[i>>1]>>((i&1)*16+8))&255u;
                    w[2*i]=I((q[i]&65535u)|(b0<<16));
                    w[2*i+1]=I((q[i]>>16)|(b1<<16));
                }
            }else{
                #pragma unroll
                for(int i=0;i<4;i++){w[2*i]=I(q[i]&65535u);w[2*i+1]=I(q[i]>>16);}
            }
        }
    }
};
enum Source {Fields,Parents,Quads};
// I0763. The two coins remain separated by the second message.
D E four_read(WordSlice p,int side,const E* weights){
    I vals[8];
    p.load8(vals);
    U a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        U32 x=U32(vals[2*i+side]);
        E w=weights[i];
        a+=U(U32(w.c0))*x;b+=U(U32(w.c0>>32))*x;
        c+=U(U32(w.c1))*x;d+=U(U32(w.c1>>32))*x;
    }
    return {add(a+59*(b>>32),b<<32),add(c+59*(d>>32),d<<32)};
}
D E eight_read(WordSlice p,int side,const E* weights){
    I v0[8],v1[8];
    p.load8(v0);
    (p+8).load8(v1);
    U a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        U32 x=U32(v0[2*i+side]);
        E w=weights[i];
        a+=U(U32(w.c0))*x;b+=U(U32(w.c0>>32))*x;
        c+=U(U32(w.c1))*x;d+=U(U32(w.c1>>32))*x;
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        U32 x=U32(v1[2*i+side]);
        E w=weights[4+i];
        a+=U(U32(w.c0))*x;b+=U(U32(w.c0>>32))*x;
        c+=U(U32(w.c1))*x;d+=U(U32(w.c1>>32))*x;
    }
    return {add(a+59*(b>>32),b<<32),add(c+59*(d>>32),d<<32)};
}
G void four_weights(E* w,const E* r,const E* s){
    int i=threadIdx.x;
    if(i<4)w[i]=(i&1?*r:ONE-*r)*(i&2?*s:ONE-*s);
}
G void eight_weights(E* w8,const E* w4,const E* r2){
    int i=threadIdx.x;
    if(i<8)w8[i]=(i<4?ONE-*r2:*r2)*w4[i&3];
}

struct ShortTotal {
    U lo,hi;
    D void push(U w,U x){
        auto cur=wide(w,x);
        U l=lo+cur.lo;
        hi+=cur.hi+(l<lo);
        lo=l;
    }
    D U finish()const{return reduce({lo,hi});}
};

// The block consumes the whole low 12-bit suffix, within one marked
// or ordinary plane. The bias disappears once per block (F5676-F5678).
G void nine(E* part,WordSlice word,Suffix eq,const E* coin,const E* z){
    constexpr I bias=I(1)<<42;
    bool right=zero(*coin);
    int lane_id=threadIdx.x&1;
    ShortTotal acc[9]{};
    int start=blockIdx.x*4096;
    for(int i=threadIdx.x/2;i<4096;i+=128){
        I pv[8];
        (word+8*(start+i)).load8(pv);
        I a=pv[0],b=pv[1],c=pv[2],d=pv[3],e=pv[4],f=pv[5],g=pv[6],h=pv[7];
        I l=right?e:a,m=right?f:b,x=right?g:c,y=right?h:d;
        I v[9]={(c-a)*(d-b),(g-e)*(h-f),(e-a)*(f-b),(g-c)*(h-d),
            (g-e-c+a)*(h-f-d+b),l+m,l*m,x+y,x*y};
        E w=eq.low[i];
        #pragma unroll
        for(int k=0;k<9;k++){
            U u=U(v[k]+(k<5?bias:0));
            acc[k].push(lane_id?w.c1:w.c0,u);
        }
    }
    E pieces[9];
    #pragma unroll
    for(int k=0;k<9;k++){
        U t=acc[k].finish();
        pieces[k]=lane_id?E{0,t}:E{t,0};
    }
    __shared__ E stat[9];
    sums(pieces,stat);
    if(threadIdx.x)return;
    #pragma unroll
    for(int k=0;k<5;k++)stat[k]=stat[k]-num(bias);
    E pole=word.pole(*z,8*start),square=pole*pole;
    E v[7]={fold(stat[0],stat[1],*coin),square-pole*stat[5]+stat[6],
        square-pole*stat[7]+stat[8],stat[right?1:0],stat[2],stat[3],stat[4]};
    #pragma unroll
    for(int k=0;k<7;k++)part[blockIdx.x*7+k]=v[k]*eq.high[blockIdx.x];
}
G void grid_message(E* out,const E* m,const E* coin){
    int i=threadIdx.x;
    if(i<2){
        E r=*coin;
        auto a=m+1+3*i;
        out[i]=fold(a[0],a[1],r)+a[2]*(r*(r-ONE));
    }
}
template<int C> D E combined(const E* v){
    if constexpr(C==1)return v[0]*v[1];
    else return v[0]*v[3]+v[1]*v[2];
}
// Consume one challenge. Two adjacent folded records, each with both
// child lanes, form exactly one item of the following message.
template<int C,Source Kind> G void next_pairs(E* dst,E* part,const E* v,WordSlice word,
        int n,const E* coin,const E* x,Suffix eq,const E* tag,const E* z){
    E sum[2]{};
    E r=*coin;
    bool right=zero(*x);
    for(int i=eq.start();i<eq.end(n);i+=eq.step()){
        E a[4*C];
        #pragma unroll
        for(int j=0;j<2;j++){
            E* u=a+2*C*j;
            int off=(2*i+j)*4*C;
            if constexpr(Kind==Parents){
                // Each group of eight signed words has one mark.
                auto p=word+8*(2*i+j);
                E pole=p.pole(*z,0);
                #pragma unroll
                for(int k=0;k<2;k++){
                    I lo=p[2*k],hi=p[2*k+1],a=p[2*k+4],b=p[2*k+5];
                    E base=pole*pole-times(pole,lo+hi)+num(lo*hi);
                    E delta=num(a*b-lo*hi)-times(pole,a+b-lo-hi);
                    u[k]=base+r*delta;
                }
            }else{
                #pragma unroll
                for(int k=0;k<2*C;k++)u[k]=fold(v[off+k],v[off+2*C+k],r);
                if constexpr(C==2)if(tag)addto(u[2],*tag*u[3]);
            }
        }
        #pragma unroll
        for(int j=0;j<4*C;j++)dst[4*C*i+j]=a[j];
        E w=eq.at(i);
        addto(sum[0],w*(right?combined<C>(a+2*C):combined<C>(a)));
        #pragma unroll
        for(int j=0;j<2*C;j++)a[j]=a[2*C+j]-a[j];
        addto(sum[1],w*combined<C>(a));
    }
    __shared__ E reduced[2];
    sums(sum,reduced);
    if(!threadIdx.x){
        part[2*blockIdx.x]=eq.finish(reduced[0]);
        part[2*blockIdx.x+1]=eq.finish(reduced[1]);
    }
}
// I0751. A scalar lane pair exchanges one component. A fraction
// lane pair scores the two cross terms of both messages in parallel.
D E swap_one(E x){
    return {__shfl_xor_sync(FULL,x.c0,1),__shfl_xor_sync(FULL,x.c1,1)};
}
D int pair_index(Suffix eq){
    return eq.span?int(blockIdx.x)*eq.span+int(threadIdx.x)/2:gid()/2;
}
template<int C> G void dual_first(E* out,const E* v,int n,const E* mix,Suffix eq){
    E sum{};
    int b=lane()&1;
    if constexpr(C==1){
        for(int i=eq.start();i<eq.end(n);i+=eq.step()){
            auto z=v+4*(i-b)+b;
            E u=z[2]-z[0],w=z[6]-z[4];
            addto(sum,eq.at(i)*((b?w:u)*swap_one(b?u:w)));
        }
    }else{
        E t=*mix;
        for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
            auto z=v+8*i;
            E u=z[4+b]-z[b],w=z[7-b]-z[3-b],k=swap_one(w);
            if(b)addto(w,t*k);
            addto(sum,eq.at(i)*(u*w));
        }
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
template<int C,Source Kind> G void dual_next(E* dst,E* part,const E* v,WordSlice word,
        int n,const E* coin,const E* x,Suffix eq,const E* tag,const E* z){
    int b=lane()&1;
    E sums2[2]{},r=*coin;
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2],c[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            if constexpr(Kind==Parents){
                auto p=word+8*k;
                E pole=p.pole(*z,0);
                I pv[8];
                p.load8(pv);
                I l=pv[2*b],h=pv[2*b+1],u=pv[2*b+4],w=pv[2*b+5];
                a[j]=pole*pole-times(pole,l+h)+num(l*h)
                    +r*(num(u*w-l*h)-times(pole,u+w-l-h));
            }else if constexpr(Kind==Quads){
                a[j]=word.pole(*z,8*k)-four_read(word+8*k,b,tag);
            }else{
                auto q=v+4*C*k;
                a[j]=fold(q[b],q[2*C+b],r);
                if constexpr(C==2){
                    c[j]=fold(q[3-b],q[7-b],r);
                    if(tag){
                        E other=swap_one(c[j]);
                        if(b)addto(c[j],*tag*other);
                    }
                    if(dst)dst[4*k+3-b]=c[j];
                }
            }
            if(dst)dst[2*C*k+b]=a[j];
        }
        E w=eq.at(i),u=right?a[1]:a[0],d=a[1]-a[0];
        if constexpr(C==1){
            E other=swap_one(b?u:d);
            addto(sums2[0],w*((b?d:u)*other));
        }else{
            addto(sums2[0],w*(u*(right?c[1]:c[0])));
            addto(sums2[1],w*(d*(c[1]-c[0])));
        }
    }
    if constexpr(C==1)if(b){sums2[1]=sums2[0];sums2[0]={};}
    __shared__ E reduced[2];
    sums(sums2,reduced);
    if(!threadIdx.x){
        part[2*blockIdx.x]=eq.finish(reduced[0]);
        part[2*blockIdx.x+1]=eq.finish(reduced[1]);
    }
}
G void selected_round(E* out,const E* part,int n){
    E sum[2]{};
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        addto(sum[0],part[2*i]);addto(sum[1],part[2*i+1]);
    }
    __shared__ E v[2];
    sums(sum,v);
    __syncthreads();
    if(threadIdx.x)return;
    out[0]=v[0];
    out[1]=v[1];
}
template<int C> G void close_layer(E* out,const E* v,const E* coin,const E* tag){
    E u[2*C];
    #pragma unroll
    for(int i=0;i<2*C;i++)u[i]=fold(v[i],v[2*C+i],*coin);
    if constexpr(C==2)u[2]=u[2]-*tag*u[3];
    #pragma unroll
    for(int i=0;i<2*C;i++)out[i]=u[i];
}
// Fuse all remaining small rounds (m <= 256 for C=1, m <= 128 for C=2) plus
// Fiat-Shamir draws and close_layer into one single-block shared-memory kernel.
template<int C> G void finish_tail_layer(const E* v,E* dst_final,Mail* mail,E* fields,E* coins,
                                         int nf0,int nc0,int abs0,int j0,int n,
                                         const E* point,const E* eq,const E* tag){
    __shared__ E sh[2][1024];
    __shared__ E sh_coin;
    __shared__ E sh_emit[2];
    int cur_m=1<<(n-j0-1);
    int total_in=8*C*cur_m;
    for(int k=threadIdx.x;k<total_in;k+=256)sh[0][k]=v[k];
    __syncthreads();
    int cur=0,cur_nf=nf0,cur_nc=nc0,cur_abs=abs0;
    int lo=n/2,hi=n-lo;
    const E* upper=eq+(2<<lo);
    for(int jj=j0;jj<n;jj++){
        if(threadIdx.x<32){
            absorb_draw(mail,fields+cur_abs,(cur_nf-cur_abs)*16,coins+cur_nc,1);
            if(!threadIdx.x)sh_coin=coins[cur_nc];
        }
        __syncthreads();
        cur_abs=cur_nf;cur_nc+=1;
        E r=sh_coin;
        bool right=zero(point[jj]);
        bool use_tag=(C==2&&jj==1&&tag!=nullptr);
        E tval=use_tag?*tag:E{};
        bool split=jj+1<lo;
        int sbits=lo-jj-1;
        const E* s_lo=split?(eq+(1<<sbits)):(upper+cur_m);
        const E* s_hi=split?(upper+(1<<hi)):nullptr;
        E sum[2]{};
        for(int i=threadIdx.x;i<cur_m;i+=256){
            E a[4*C];
            #pragma unroll
            for(int p2=0;p2<2;p2++){
                E* u=a+2*C*p2;
                int off=(2*i+p2)*4*C;
                #pragma unroll
                for(int k=0;k<2*C;k++)u[k]=fold(sh[cur][off+k],sh[cur][off+2*C+k],r);
                if constexpr(C==2)if(use_tag)addto(u[2],tval*u[3]);
            }
            #pragma unroll
            for(int k=0;k<4*C;k++)sh[cur^1][4*C*i+k]=a[k];
            E w=split?(s_lo[i&((1<<sbits)-1)]*s_hi[i>>sbits]):s_lo[i];
            addto(sum[0],w*(right?combined<C>(a+2*C):combined<C>(a)));
            #pragma unroll
            for(int k=0;k<2*C;k++)a[k]=a[2*C+k]-a[k];
            addto(sum[1],w*combined<C>(a));
        }
        sums(sum,sh_emit);
        __syncthreads();
        if(threadIdx.x<2)fields[cur_nf+threadIdx.x]=sh_emit[threadIdx.x];
        __syncthreads();
        cur_nf+=2;cur^=1;cur_m>>=1;
    }
    if(threadIdx.x<32){
        absorb_draw(mail,fields+cur_abs,(cur_nf-cur_abs)*16,coins+cur_nc,1);
        if(!threadIdx.x)sh_coin=coins[cur_nc];
    }
    __syncthreads();
    if(!threadIdx.x){
        E u[2*C];
        E r=sh_coin;
        #pragma unroll
        for(int k=0;k<2*C;k++)u[k]=fold(sh[cur][k],sh[cur][2*C+k],r);
        if constexpr(C==2)u[2]=u[2]-*tag*u[3];
        #pragma unroll
        for(int k=0;k<2*C;k++)dst_final[k]=u[k];
    }
}
// Round zero is bound before entry. The last draw has no next message.
template<int C> inline E* continue_layer(Program& p,E* v,E* part,int n,
        const E* point,E* eq,const E* tag,const E* z=nullptr,
        WordSlice word={},int begin=1){
    int lo=n/2,hi=n-lo;
    auto upper=eq+(2<<lo);
    constexpr int TAIL_M=C==1?128:64;
    for(int j=begin;j<n;j++){
        int m=1<<(n-j-1),grid=blocks(m);
        if(m<=TAIL_M && !(j==1&&word.low) && p.zk_pads==nullptr){
            int rem=n-j;
            E* dst_final=v-2*C;
            finish_tail_layer<C><<<1,256,0,p.s>>>(v,dst_final,p.mail,p.fields,p.coins,
                p.nf,p.nc,p.absorbed,j,n,point,eq,tag);
            p.nf+=2*rem;
            p.nc+=rem+1;
            p.absorbed=p.nf;
            need(p.nf<=MAX_FIELDS,"too many fields");
            need(p.nc<12*1024*1024,"too many coins");
            return dst_final;
        }
        Suffix suffix=j+1<lo?Suffix{eq+(1<<(lo-j-1)),upper+(1<<hi),lo-j-1}:
                            Suffix{upper+m,nullptr,0};
        suffix.tile(m,grid);
        auto dst=v-size_t(4*C)*m;
        auto coin=p.draw();
        if(m>=256){
            if(j==1&&word.low)
                dual_next<1,Parents><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z);
            else dual_next<C,Fields><<<grid,256,0,p.s>>>(dst,part,v,{},m,coin,point+j,suffix,j==1?tag:nullptr,z);
        }else if(j==1&&word.low){
            next_pairs<1,Parents><<<grid,256,0,p.s>>>(dst,part,nullptr,word,m,coin,point+j,suffix,nullptr,z);
        }else{
            next_pairs<C,Fields><<<grid,256,0,p.s>>>(dst,part,v,{},m,coin,point+j,suffix,j==1?tag:nullptr,z);
        }
        selected_round<<<1,grid<32?32:256,0,p.s>>>(p.emit(2),part,grid);
        v=dst;
    }
    auto dst=v-2*C;
    close_layer<C><<<1,1,0,p.s>>>(dst,v,p.draw(),tag);
    return dst;
}
G void prepend(E* dst,const E* src,int n){
    int i=threadIdx.x;
    if(i<=n)dst[i]=src[i?i-1:n];
}
// Store a complete tree at its standard heap indices. After a level's
// claim is checked its ancestors are dead and can hold this level's folds.
template<int C> E* descend_layer(Program& p,E* heap,const E* point,int n,const E* tag,bool child){
    Scope tmp(p.a);
    auto v=heap+size_t(2*C)*(1<<n);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo;
    E *eq=p.a.get<E>((2<<lo)+(2<<hi)),*upper=eq+(2<<lo);
    if(n){
        suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
        auto part=p.a.get<E>(2*32768);
        int m=1<<(n-1),grid=blocks(m);
        Suffix suffix=1<lo?Suffix{eq+(1<<(lo-1)),upper+(1<<hi),lo-1}:
                           Suffix{upper+m,nullptr,0};
        suffix.tile(m,grid);
        if(m>=256)dual_first<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
        else first_difference<C><<<grid,256,0,p.s>>>(part,v,m,tag,suffix);
        first(p,part,grid);
        if(n>=2)v=continue_layer<C>(p,v,part,n,point,eq,tag);
        else{
            auto dst=v-2*C;
            pairs<2*C><<<1,256,0,p.s>>>(dst,v,m,p.draw());
            v=dst;
        }
    }
    copy(p,p.emit(2*C),v,2*C);
    if(!child)return r;
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
template<int C> E* descend(Program& p,E* heap,int depth,bool last=false,bool ready=false){
    constexpr int root=C==1?2:1;
    for(int i=depth-1-int(ready);i>=0;i--){
        int m=root<<i;
        ascend<C><<<blocks(m),256,0,p.s>>>(heap+C*m,heap+2*C*m,m);
    }
    copy(p,p.emit(2),heap+2,2);
    E* point=C==1?p.draw():nullptr;
    for(int i=0;i<depth-int(last);i++){
        auto tag=C==1?nullptr:p.draw();
        point=descend_layer<C>(p,heap,point,i+(C==1),tag,true);
    }
    return point;
}
// The final two word layers are restored from the original source.
// F3929/F3934. Only a signed product of widened differences remains.
// The single-pole path uses one item per four words.
D E pair_product(E z,E square,I a,I b){
    return square-times(z,a+b)+num(a*b);
}
D E four_val(WordSlice word,int i,const E* z){
    auto p=word+4*i;
    E l=p.pole(*z,0),ll=l*l;
    I pv[4];
    p.load4(pv);
    return pair_product(l,ll,pv[0],pv[1])*pair_product(l,ll,pv[2],pv[3]);
}
D E parent_val(WordSlice word,int k,int b,E r,const E* z){
    auto p=word+8*k;
    E pole=p.pole(*z,0);
    I pv[8];
    p.load8(pv);
    I l=pv[2*b],h=pv[2*b+1],u=pv[2*b+4],w=pv[2*b+5];
    return pole*pole-times(pole,l+h)+num(l*h)+r*(num(u*w-l*h)-times(pole,u+w-l-h));
}
G void eight_words(E* out,WordSlice word,int n,const E* z){
    for(int i=gid();i<n;i+=stride()){
        auto p=word+8*i;
        E l=p.pole(*z,0),ll=l*l;
        I pv[8];
        p.load8(pv);
        E a=pair_product(l,ll,pv[0],pv[1])*pair_product(l,ll,pv[2],pv[3]);
        E b=pair_product(l,ll,pv[4],pv[5])*pair_product(l,ll,pv[6],pv[7]);
        out[i]=a*b;
    }
}
G void dual_first_four(E* out,WordSlice word,int n,Suffix eq,const E* z){
    E sum{};
    int b=lane()&1;
    for(int i=eq.start();i<eq.end(n);i+=eq.step()){
        int base=4*(i-b)+b;
        E u=four_val(word,base+2,z)-four_val(word,base,z);
        E w=four_val(word,base+6,z)-four_val(word,base+4,z);
        addto(sum,eq.at(i)*((b?w:u)*swap_one(b?u:w)));
    }
    E total=all(sum);
    if(!threadIdx.x)out[blockIdx.x]=eq.finish(total);
}
G void dual_next_four(E* dst,E* part,WordSlice word,int n,const E* coin,const E* x,Suffix eq,const E* z){
    int b=lane()&1;
    E sums2[2]{},r=*coin;
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            a[j]=fold(four_val(word,4*k+b,z),four_val(word,4*k+2+b,z),r);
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
G void dual_next_parents2(E* dst,E* part,WordSlice word,int n,const E* c0,const E* c1,const E* x,Suffix eq,const E* z){
    int b=lane()&1;
    E sums2[2]{},r0=*c0,r1=*c1;
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            a[j]=fold(parent_val(word,2*k,b,r0,z),parent_val(word,2*k+1,b,r0,z),r1);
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
G void dual_next_quads2(E* dst,E* part,WordSlice word,int n,const E* x,Suffix eq,const E* w8,const E* z){
    int b=lane()&1;
    E sums2[2]{};
    bool right=zero(*x);
    for(int i=pair_index(eq);i<eq.end(n);i+=eq.step()/2){
        E a[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=2*i+j;
            a[j]=word.pole(*z,16*k)-eight_read(word+16*k,b,w8);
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
inline E* grandparent_layer(Program& p,E* heap,WordSlice word,const E* point,int n,const E* z){
    Scope tmp(p.a);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo,m0=1<<(n-1),g0=blocks(m0);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi)),upper=eq+(2<<lo);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(2*32768);
    Suffix s0{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
    s0.tile(m0,g0);
    dual_first_four<<<g0,256,0,p.s>>>(part,word,m0,s0,z);
    first(p,part,g0);
    int m1=1<<(n-2),g1=blocks(m1);
    Suffix s1{eq+(1<<(lo-2)),upper+(1<<hi),lo-2};
    s1.tile(m1,g1);
    auto v=heap+(1<<n);
    dual_next_four<<<g1,256,0,p.s>>>(v,part,word,m1,p.draw(),point+1,s1,z);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,g1);
    v=continue_layer<1>(p,v,part,n,point,eq,nullptr,nullptr,{},2);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
D E marked_product(E x){return {add(x.c1,x.c1),x.c0};}
G void pair_curve(E* out,WordSlice word,int n,Suffix eq,const E* poles){
    E part[3]{};
    for(int i=eq.start();i<eq.end(n);i+=eq.step()){
        auto p=word+8*i;
        I pv[8];
        p.load8(pv);
        I a=pv[0],b=pv[1],c=pv[2],d=pv[3],f=pv[4],g=pv[5],h=pv[6],j=pv[7];
        I u=f+g-a-b,v=h+j-c-d,l=f*g-a*b,r=h*j-c*d;
        // F4326-F4328. The magnitude can now require 80 bits.
        U mul=reduce(wide(U(l<0?-l:l),U(r<0?-r:r)));
        if((l<0)!=(r<0))mul=sub(0,mul);
        E w=eq.at(i);
        E x{reduce(wide(w.c0,mul)),reduce(wide(w.c1,mul))};
        E y=times(w,l*v+r*u),z=times(w,u*v);
        if(p.marked(0)){
            // F4324. A grid-stride block can cross the mark boundary.
            E k=marked_product(z);
            addto(x,marked_product(y+k));
            addto(y,k+k);
        }
        addto(part[0],x);addto(part[1],y);addto(part[2],z);
    }
    __shared__ E v[3];
    sums(part,v);
    __syncthreads();
    if(!threadIdx.x){
        E a=*poles;
        out[blockIdx.x]=eq.finish(v[0]-a*v[1]+a*a*v[2]);
    }
}
G void four_words(E* out,WordSlice word,int n,const E* z){
    for(int i=gid();i<n;i+=stride()){
        auto p=word+4*i;
        E l=p.pole(*z,0),ll=l*l;
        I pv[4];
        p.load4(pv);
        out[i]=pair_product(l,ll,pv[0],pv[1])*pair_product(l,ll,pv[2],pv[3]);
    }
}
inline E* parent_layer(Program& p,E* heap,WordSlice word,const E* point,int n,const E* poles){
    Scope tmp(p.a);
    auto r=p.coins+p.nc;
    int lo=n/2,hi=n-lo,m=1<<(n-1),grid=blocks(m);
    auto eq=p.a.get<E>((2<<lo)+(2<<hi)),upper=eq+(2<<lo);
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto part=p.a.get<E>(2*32768);
    if(!p.low_vram){
        Suffix short_eq{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
        short_eq.tile(m,grid);
        pair_curve<<<grid,256,0,p.s>>>(part,word,m,short_eq,poles);
        first(p,part,grid);
        auto v=continue_layer<1>(p,heap+(2<<n),part,n,point,eq,nullptr,poles,word);
        copy(p,p.emit(2),v,2);
        p.draw();
        auto next=p.grab(n+1);
        prepend<<<1,32,0,p.s>>>(next,r,n);
        return next;
    }
    // The high coordinate is an ordinary word coordinate.
    Suffix short_eq{eq+(1<<(lo-1)),upper+(1<<hi),lo-1};
    short_eq.tile(m,grid);
    pair_curve<<<grid,256,0,p.s>>>(part,word,m,short_eq,poles);
    first(p,part,grid);
    int m1=1<<(n-2),g1=blocks(m1);
    Suffix s1{eq+(1<<(lo-2)),upper+(1<<hi),lo-2};
    s1.tile(m1,g1);
    auto c0=p.draw();
    dual_next<1,Parents><<<g1,256,0,p.s>>>(nullptr,part,nullptr,word,m1,c0,point+1,s1,nullptr,poles);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,g1);
    int m2=1<<(n-3),g2=blocks(m2);
    Suffix s2{eq+(1<<(lo-3)),upper+(1<<hi),lo-3};
    s2.tile(m2,g2);
    auto c1=p.draw();
    auto v=heap+(1<<(n-1));
    dual_next_parents2<<<g2,256,0,p.s>>>(v,part,word,m2,c0,c1,point+2,s2,poles);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,g2);
    v=continue_layer<1>(p,v,part,n,point,eq,nullptr,nullptr,{},3);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(n+1);
    prepend<<<1,32,0,p.s>>>(next,r,n);
    return next;
}
inline E* start_words(Program& p,E* heap,WordSlice word,const E* point,
                       E* eq,const E* z){
    constexpr int d=29,lo=14,hi=15,grid=32768;
    auto part=p.a.get<E>(7*grid);
    auto upper=eq+(2<<lo)+(1<<hi);
    Suffix after2{eq+(1<<(lo-2)),upper,lo-2};
    after2.tile(1<<(d-2),grid);
    need(after2.span==4096 && M%32768==0 && word.start%32768==0 && word.count%32768==0,
         "weighted grid alignment");
    nine<<<grid,256,0,p.s>>>(part,word,after2,point+1,z);
    auto sums7=p.a.get<E>(7);
    p.total<7>(sums7,part,grid);
    copy(p,p.emit(),sums7,1);
    auto first_coin=p.draw();
    grid_message<<<1,32,0,p.s>>>(p.emit(2),sums7,first_coin);
    auto second=p.draw();
    auto w=p.a.get<E>(4);
    four_weights<<<1,32,0,p.s>>>(w,first_coin,second);
    Suffix after3{eq+(1<<(lo-3)),upper,lo-3};
    after3.tile(1<<(d-3),grid);
    if(!p.low_vram){
        auto v=heap+(1<<(d-1));
        dual_next<1,Quads><<<grid,256,0,p.s>>>(v,part,nullptr,word,1<<(d-3),
            second,point+2,after3,w,z);
        selected_round<<<1,256,0,p.s>>>(p.emit(2),part,grid);
        return continue_layer<1>(p,v,part,d,point,eq,nullptr,nullptr,{},3);
    }
    dual_next<1,Quads><<<grid,256,0,p.s>>>(nullptr,part,nullptr,word,1<<(d-3),
        second,point+2,after3,w,z);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,grid);
    auto third=p.draw();
    auto w8=p.a.get<E>(8);
    eight_weights<<<1,32,0,p.s>>>(w8,w,third);
    Suffix after4{eq+(1<<(lo-4)),upper,lo-4};
    after4.tile(1<<(d-4),grid);
    auto v=heap+(1<<(d-2));
    dual_next_quads2<<<grid,256,0,p.s>>>(v,part,word,1<<(d-4),point+3,after4,w8,z);
    selected_round<<<1,256,0,p.s>>>(p.emit(2),part,grid);
    return continue_layer<1>(p,v,part,d,point,eq,nullptr,nullptr,{},4);
}
inline E* word_layer(Program& p,WordSlice word,int depth,const E* z){
    Scope tmp(p.a);
    int n=1<<depth,d=depth-1;
    need(depth==30,"weighted grid depth");
    E* heap;
    E* point;
    if(!p.low_vram){
        heap=p.a.get<E>(size_t(n));
        four_words<<<blocks(n/4),256,0,p.s>>>(heap+n/4,word,n/4,z);
        auto prev=descend<1>(p,heap,d-2);
        point=parent_layer(p,heap,word,prev,d-1,z);
    }else{
        heap=p.a.get<E>(size_t(n)/4);
        eight_words<<<blocks(n/8),256,0,p.s>>>(heap+n/8,word,n/8,z);
        auto prev=descend<1>(p,heap,d-3);
        prev=grandparent_layer(p,heap,word,prev,d-2,z);
        point=parent_layer(p,heap,word,prev,d-1,z);
    }
    auto r=p.coins+p.nc;
    int lo=d/2,hi=d-lo;
    auto eq=p.a.get<E>((2<<lo)+(2<<hi));
    suffixes<<<blocks((2<<lo)+(2<<hi)),256,0,p.s>>>(eq,point,lo,hi);
    auto v=start_words(p,heap,word,point,eq,z);
    copy(p,p.emit(2),v,2);
    p.draw();
    auto next=p.grab(depth);
    prepend<<<1,32,0,p.s>>>(next,r,d);
    return next;
}
// F4272–F4274. Key bits first, followed by five digit bits and one trial.
template<int WIDTH> G void count_leaves(E* out,const E* z,const S* source){
    constexpr int n=32<<WIDTH;
    for(int i=gid();i<2*n;i+=stride()){
        E key=num(i&((1<<WIDTH)-1))+(WIDTH==20?MARK:E{});
        I digit=source[i&(n-1)];
        out[i]=i>=n?z[1]-num(digit):ONE+times(z[0]-key-ONE,digit);
    }
}
template<int WIDTH> inline E* count_layer(Program& p,const E* z,const S* data){
    Scope tmp(p.a);
    constexpr int n=64<<WIDTH;
    E* heap=p.a.get<E>(2*n);
    count_leaves<WIDTH><<<blocks(n),256,0,p.s>>>(heap+n,z,data);
    for(int m=n/2;m>=64;m>>=1)
        ascend<1><<<blocks(m),256,0,p.s>>>(heap+m,heap+2*m,m);
    copy(p,p.emit(64),heap+64,64);
    auto point=p.draw(6);
    for(int i=0;i<WIDTH;i++)
        point=descend_layer<1>(p,heap,point,6+i,nullptr,true);
    return point;
}
struct Ranges{
    const E *time[2],*lane[2],*poles,*count[2],*tag;
    E* plane;
    D E at(int p,int t,int k)const{return plane[p]*time[p>>11][t]*lane[p>>11][k];}
};
G void plane_weight(E* plane,const E* q,const E* tag){
    int i=gid();
    if(i<2048)plane[i]=*tag*chi(q,11,i);
}
inline Ranges ranges(Program& p,const S* source){
    auto z=price(p);
    E* end[2];Ranges ret{};ret.poles=z;
    for(int i=0;i<2;i++){
        int start=i<<30;
        WordSlice word{i?p.x.word_hi:p.x.word_lo,p.x.high,start-WIDE*M,(WORDS-WIDE)*M,start,i==0};
        end[i]=word_layer(p,word,30,z);
    }
    ret.count[0]=count_layer<16>(p,z,source+CNT*M);
    ret.count[1]=count_layer<20>(p,z,source+CNT*M+NDIG);
    ret.tag=p.draw(4);
    ret.plane=p.a.get<E>(WORDS);
    for(int i=0;i<2;i++){
        ret.lane[i]=p.eq(end[i],9);
        ret.time[i]=p.eq(end[i]+9,10);
        plane_weight<<<8,256,0,p.s>>>(ret.plane+i*2048,end[i]+19,ret.tag+2+i);
    }
    GPU(cudaGetLastError());
    return ret;
}
} // namespace q4
