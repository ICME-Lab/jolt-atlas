#pragma once
#include "prefix.cuh"
#include "inference.cuh"

namespace q4 {
// DeviceBins.lean proves that each atomic operation consumes exactly
// one modulus of potential. A correction can overflow a second time.
using Word = unsigned long long;
struct Bins {
    Word* data;
    bool single;
    D void update(int i,U v)const{
        if(single){
            auto p=data+i;
            while(v){
                U before=atomicAdd(p,Word(v));
                v=before+v<before?59:0;
            }
        }else{
            atomicAdd(data+2*i,Word(U32(v)));
            atomicAdd(data+2*i+1,Word(v>>32));
        }
    }
    D U value(int i)const{
        if(single){
            U v=data[i];
            return v>=modulus?v-modulus:v;
        }
        U lo=data[2*i],hi=data[2*i+1],sum=lo+(hi<<32);
        return reduce({sum,(hi>>32)+(sum<lo)});
    }
    D void put(int i,E v)const{update(2*i,v.c0);update(2*i+1,v.c1);}
    D E at(int i)const{return {value(2*i),value(2*i+1)};}
};
inline Bins empty(Program& p,int n,bool single){
    size_t count=n*(single?2:4);
    Word* a=p.a.get<Word>(count);
    GPU(cudaMemsetAsync(a,0,count*sizeof(Word),p.s));
    return {a,single};
}
// Independent row-lane and column vectors. No product is reused across tests.
G void factors(E* y,const E* x,int rows,int cols,int lanes){
    for(int i=gid();i<rows*cols*lanes;i+=stride()){
        int k=i/lanes;
        y[i]=x[k/cols*lanes+i%lanes]*x[rows*lanes+k%cols];
    }
}
inline E* factored(Program& p,int rows,int cols,int lanes=1){
    auto v=p.draw(rows*lanes+cols);
    auto out=p.grab(rows*cols*lanes);
    factors<<<blocks(rows*cols*lanes),256,0,p.s>>>(out,v,rows,cols,lanes);
    return out;
}

struct Exact{
    const E *row,*u,*z,*time,*col,*rho;
    E* beta;
    D E b(int t)const{return *u*row[t];}
    D E y(int t)const{return time[t]*(rho[0]+rho[1]*b(t));}
    D E q(int t,I step)const{return time[t]*(rho[0]*(*z)-rho[1]*b(t)*(num(2*step)+*z));}
};
// I0725. Recover each listed coarse dot from its one displacement.
G void cross_score(E* out,Trace x,Model m,const E* tags){
    E v{};
    int n=x.offset[T]<=EDGE?x.offset[T]:0;
    for(int i=gid();i<n;i+=stride()){
        auto e=x.edges[i];auto sc=x.screen[e.t];
        I dot=floor_div(sc.cut,8192LL*sc.step)-I(sc.e)*m.c->radius[e.id]+RAD
             -x.wide(OUT,idx(e.t,e.id));
        addto(v,times(tags[i],dot));
    }
    v=all(v);if(!threadIdx.x)out[blockIdx.x]=v;
}
G void joined_scores(E* out,Shape h,Trace x,Model m,const E* tags,Exact e){
    for(int i=gid();i<4096*T;i+=stride()){
        int t=i/4096,j=i%4096;
        E a{},b{};
        if(t>=h.first()&&t<h.t&&j<H&&x.offset[T]<=EDGE){
            int q=x.read(COARSE,idx(t,j));
            I y=I(x.height(ST-1,idx(t,j)))*m.c->gain[j];
            a=num(y)+times(*e.z,q);
            b=e.b(t)*(num(y-2*I(x.screen[t].step)*8192*q)-times(*e.z,q));
            for(unsigned v=x.offset[t];v<x.offset[t+1];v++)
                addto(b,times(tags[v],m.w[tile(x.edges[v].id,j)]));
        }
        out[2*i]=a;out[2*i+1]=b;
    }
}
G void collect_edges(Trace x,const E* tags,Exact e,Bins weights){
    int n=x.offset[T]<=EDGE?x.offset[T]:0;
    for(int i=gid();i<n;i+=stride()){
        auto row=x.edges[i];
        weights.put(row.id,tags[i]*e.time[row.t]);
    }
}
G void edge_weights(Bins weights,Exact e){
    for(int i=gid();i<PAD;i+=stride())e.beta[i]=e.rho[1]*weights.at(i);
}
inline Exact exact(Program& p,bool single){
    auto tags=factored(p,512,T);
    Exact e{p.draw(T),p.draw(),nullptr,nullptr,nullptr,nullptr,p.a.get<E>(PAD)};
    auto s=p.s;
    E* point;
    {
        Scope tmp(p.a);
        auto parts=p.a.get<E>(2048);
        cross_score<<<2048,256,0,s>>>(parts,p.x,p.model,tags);
        p.total<1>(p.emit(),parts,2048);
        e.z=p.draw();
        auto out=p.a.get<E>(2*T*4096);
        joined_scores<<<blocks(T*4096),256,0,s>>>(out,p.h,p.x,p.model,tags,e);
        point=batch<2>(p,out,1,22).point;
    }
    e.rho=p.draw(2);e.time=p.eq(point+12,10);e.col=p.eq(point,12,H);
    Scope scratch(p.a);
    auto ids=empty(p,PAD,single);
    collect_edges<<<blocks(EDGE),256,0,s>>>(p.x,tags,e,ids);
    edge_weights<<<blocks(PAD),256,0,s>>>(ids,e);
    return e;
}
} // namespace q4
