#pragma once
#include "lookup.cuh"

namespace q4 {
// F5489-F5492. Query planes 0..287 carry Q and its reflected prefix.
// Key planes 288..359 carry up to 21 more scalar products.
constexpr I INV_RADIX=-2813905342176428023LL;
constexpr int NQUERY=8*L,NMOM=10*L;
struct Moments {
    E *tag,*clock,*z,*mix,*time,*lane,*plane;
    D E scale(int j,int t,int i)const{return tag[7*j+i]*clock[t];}
    D E weight(int j,int k)const{return plane[NQUERY+3*k+j/K]*lane[j%K];}
    D E left(int j,int k)const{return mix[0]*(*z)*weight(j,k);}
    D E right(int j,int k)const{return mix[1]*weight(j,k);}
};
D int energy_plane(int plane){
    return plane<NQUERY?10*(plane/8)+plane%8:10*((plane-NQUERY)/2)+8+plane%2;
}
G void prefixes_range(E* data,Trace x,Coeff o,int p0,int p1){
    int idx0=p0*K+gid();
    if(idx0>=p1*K)return;
    int h=idx0/128;
    int q=ROT+10*(h/32)+h%32/4,k=ROT+10*(h/32)+8+h%32/16;
    int col=(h/4)%4*128+idx0%128;
    E acc{},rev{};
    #pragma unroll 1
    for(int t=0;t<T;t++){
        int j=(idx0/K-p0)*M+t*K+idx0%K,u=h*T+t;
        int w=x.read(k,t*K+col);
        addto(acc,times(o.key[u],w));
        data[2*j]=num(x.read(q,t*K+idx0%K));
        data[2*j+1]=o.query[u]*(t<T/2?rev:acc)+(t<T/2?times(o.diag[u],w):E{});
        if(t<T/2)addto(rev,times(o.key[h*T+T-1-t],w));
    }
}
G void head_products_range(E* data,Trace x,const Constants* c,Ranges r,Moments m,int p0){
    for(int row=gid()/32;row<YH*T;row+=stride()/32){
        int j=row/T,t=row%T,l=j/40,h=j%40,plane=j/4;
        int power=1<<c->exp[l][h];
        E f{},g{},b{},w{};
        #pragma unroll 1
        for(int a=lane();a<128;a+=32){
            int k=h%4*128+a,i=t*K+k;
            I y=I(x.read(Y+12*l+h/4,i))*power,mate=I(x.read(Y+12*l+h/4,i^64))*power;
            I n=mul_phase(c,l,h,t,a,y,mate);
            I o=x.read(ROT+plane,i),aux=x.ordinary(AUX+plane,i);
            E u=r.at(LOW+plane,t,k),v=r.at(AUX+plane,t,k);
            E high=times(times(u,aux),INV_RADIX);
            addto(f,times(u,HALF_WORD)+times(u,BASE-aux)+times(v,n-aux));
            addto(g,times(u,HALF_WORD)-times(u,o)-high);
            addto(b,neg(high));
            addto(w,high-u+times(v,HALF_WORD)-times(v,o));
        }
        f=warp(f);g=warp(g);b=warp(b);w=warp(w);
        if(lane())continue;
        int pos=j/K*M+t*K+j%K;
        auto word=[&](int k)->I{return x.ordinary(HEAD+3*k,pos);};
        I a=word(0)+BASE*word(1),root=a+word(2)+BASE*word(3);
        I base=word(6),d=64*root+word(7),q=word(8),s=word(10),step=2*base+1-s;
        E v[7];
        #pragma unroll
        for(int i=0;i<7;i++)v[i]=m.scale(j,t,i);
        E left[7]={num(root),num(q+1),num(s),num(d),num(step),num(word(11)),num(a-4295)};
        E right[7]={times(v[0],root),times(v[1],word(9))-times(v[6],step)+times(v[3],s),
            f+times(v[2],s-1)-v[3]+times(v[4],base)-times(v[5],64*root)+times(v[6],BASE),
            g+v[6],b+v[6],w+v[5]-v[6],times(v[0],4)};
        #pragma unroll
        for(int i=0;i<7;i++){
            int k=2*((NQUERY+3*i-p0)*M+pos);
            data[k]=left[i];data[k+1]=right[i];
        }
    }
}
template<bool fold> G void polar_range(E* data,E* part,Trace x,const Constants* c,Moments m,int p0,int np){
    E v[3]{};
    for(int i=gid();i<np*M;i+=stride()){
        int b=energy_plane(p0+i/M),l=b/10,h=(b%10)*4+(i%K)/128,t=(i%M)/K;
        int power=2*c->exp[l][h];
        I y=x.read(Y+12*l+b%10,i%M);
        E a=times(m.scale(b*4+(i%K)/128,t,0),-(I(128)<<power)*y);
        E u=data[2*i],w=data[2*i+1];
        if constexpr(fold){
            data[2*i]=num(y)+*m.z*u;
            data[2*i+1]=w+*m.z*a;
        }else{
            addto(v[0],times(w,y));
            addto(v[1],u*w+times(a,y));
            addto(v[2],u*a);
        }
    }
    if constexpr(!fold){
        __shared__ E reduced[3];
        sums(v,reduced);
        if(!threadIdx.x){
            for(int k=0;k<3;k++)addto(part[3*blockIdx.x+k],reduced[k]);
        }
    }
}
G void product_message2_accum(E* dst,const E* table,int n){
    E v[2]{};
    for(int i=gid();i<n;i+=stride()){
        auto a=table+4*i,b=a+2;
        addto(v[0],a[0]*a[1]);
        addto(v[1],(b[0]-a[0])*(b[1]-a[1]));
    }
    __shared__ E reduced[2];
    sums(v,reduced);
    if(!threadIdx.x){
        addto(dst[2*blockIdx.x],reduced[0]);
        addto(dst[2*blockIdx.x+1],reduced[1]);
    }
}
G void pad_heads(E* out,const E* in){
    int i=gid();
    out[i]=i<2*NMOM?in[i]:E{};
}
inline Moments moments(Program& p,Ranges r,Coeff o){
    auto s=p.s;
    Moments m{p.draw(7*YH),p.draw(T)};
    E* point;
    {
        Scope tmp(p.a);
        constexpr int CP=90;
        static_assert(NMOM%CP==0 && NQUERY>=3*CP);
        auto chunk=p.a.get<E>(2*CP*M);
        auto data=p.a.get<E>(NMOM*M);
        auto part=p.a.get<E>(3*32768);
        auto fill_chunk=[&](int p0){
            int p1=p0+CP;
            if(p1>NQUERY){
                int z0=max(p0,NQUERY);
                GPU(cudaMemsetAsync(chunk+size_t(2*(z0-p0))*M,0,size_t(2*(p1-z0))*M*sizeof(E),s));
            }
            if(p0<NQUERY){
                int q1=min(p1,NQUERY);
                prefixes_range<<<(q1-p0)*K/128,128,0,s>>>(chunk,p.x,o,p0,q1);
            }
            if(p1>NQUERY)head_products_range<<<32768,128,0,s>>>(chunk,p.x,p.model.c,r,m,p0);
        };
        GPU(cudaMemsetAsync(part,0,3*32768*sizeof(E),s));
        for(int p0=0;p0<NMOM;p0+=CP){
            fill_chunk(p0);
            polar_range<false><<<32768,256,0,s>>>(chunk,part,p.x,p.model.c,m,p0,CP);
        }
        p.total<3>(p.emit(3),part,32768);
        m.z=p.draw();
        GPU(cudaMemsetAsync(part,0,2*32768*sizeof(E),s));
        for(int p0=0;p0<NMOM;p0+=CP){
            fill_chunk(p0);
            polar_range<true><<<32768,256,0,s>>>(chunk,nullptr,p.x,p.model.c,m,p0,CP);
            product_message2_accum<<<32768,256,0,s>>>(part,chunk,CP*(M/2));
        }
        point=p.coins+p.nc;
        p.total<2>(p.emit(2),part,32768);
        auto coin0=p.draw();
        for(int p0=0;p0<NMOM;p0+=CP){
            fill_chunk(p0);
            polar_range<true><<<32768,256,0,s>>>(chunk,nullptr,p.x,p.model.c,m,p0,CP);
            pairs<2><<<32768,256,0,s>>>(data+size_t(p0)*M,chunk,CP*(M/2),coin0);
        }
        batch<2>(p,data,NMOM,18,false,chunk);
        pad_heads<<<4,256,0,s>>>(chunk,data);
        batch<2>(p,chunk,1,9,true,data);
    }
    m.mix=p.draw(2);
    m.time=p.eq(point+9,10);m.lane=p.eq(point,9);m.plane=p.eq(point+19,9);
    GPU(cudaGetLastError());
    return m;
}
} // namespace q4
