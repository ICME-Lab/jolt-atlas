#pragma once
#include "lookup.cuh"

namespace q3 {
struct Coeff {
    E *gate_time,*gate_beta;
    E *key,*query,*diag,*wq,*wd;
    E *value,*eta;
    D E* time(Shape h,int b)const{return gate_time+b*h.n;}
};
G void gate_coeff(Shape h,Test a,Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*K;i+=stride()){
        int b=p.start+i/K,j=i%K;
        E s=chi(p.point+h.b+10,dim,i/K);
        E v=s*chi(p.point,10,j);
        o.gate_beta[2*b*K+j]=*p.g*v;
        o.gate_beta[(2*b+1)*K+j]=*p.w*v*(*a.z);
        if(j<h.n){
            E u=j<h.t?chi(p.point+10,h.b,j):E{};
            o.time(h,2*b)[j]=u;
            o.time(h,2*b+1)[j]=u*a.ff(b,j);
        }
    }
}
G void triangle_coeff(Shape h,Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*h.n;i+=stride()){
        int q=h.n/2,t=i%h.n,b=p.start+i/h.n,k=t<q?q-1-t:t-q;
        int j=b*h.n+t;
        E s=chi(p.point+2*h.b-1,dim,i/h.n);
        E m=t<h.t?s*chi(p.point+h.b,h.b-1,k):E{};
        o.key[j]=chi(p.point,h.b,t);
        o.query[j]=neg(*p.g*m);
        o.wq[j]=*p.w*m;
    }
}
G void diagonal_coeff(Shape h,Piece p,Coeff o,int dim){
    for(int i=gid();i<p.used*h.n;i+=stride()){
        int t=i%h.n,b=p.start+i/h.n;
        int j=b*h.n+t;
        E s=chi(p.point+h.b-1,dim,i/h.n);
        E m=t<min(h.t,h.n/2)?s*chi(p.point,h.b-1,t):E{};
        o.diag[j]=neg(*p.g*m);
        o.wd[j]=*p.w*m;
    }
}
G void discharge(Shape h,Trace x,Test a,Coeff o,const E* eta){
    int head=gid();
    if(head>=A)return;
    E k=*eta*square(*a.z);
    if(!head)*o.eta=k;
    int i=head*h.n;
    E hi{},lo{};
    for(int t=h.n-1;t>=0;t--){
        E u=a.att(head,t),s=u*o.wq[i+t],tail;
        if(t>=h.n/2){
            addto(hi,s);
            tail=hi*o.key[i+t];
        }else{
            tail=hi*o.key[i+t]+lo*o.key[i+h.n-1-t]+u*o.wd[i+t];
            addto(lo,s);
        }
        o.value[i+t]=t<h.t?*a.z*tail-times(k*u,MASS-x.rows[head*h.t+t].total):E{};
    }
}
inline Coeff lookup(Program& p,Test& a,const device::Stack& late,bool single,Query& query){
    auto h=p.h;auto s=p.s;
    auto v=pieces(h);
    other(p,a);
    {
        Scope tmp(p.a);
        auto table=bind_table(p,a,late,single);
        Poles poles{p.draw(),p.draw(),p.draw()};
        for(auto& piece:v)fraction(p,a,piece,poles);
        query=dictionary_end(p,a,table,poles,late);
    }
    auto g=[&](){return p.a.get<E>(A*h.n);};
    Coeff o{p.a.get<E>(2*F*h.n),p.a.get<E>(2*F*K),g(),g(),g(),g(),g(),g(),p.a.get<E>(1)};
    for(auto& t:v){
        t.g=p.draw();t.w=p.draw();
        int d=bits(t.n/t.step);
        if(t.kind==Gate)gate_coeff<<<blocks(t.used*K),256,0,s>>>(h,a,t,o,d);
        if(t.kind==Triangle)triangle_coeff<<<blocks(t.used*h.n),256,0,s>>>(h,t,o,d);
        if(t.kind==Diagonal)diagonal_coeff<<<blocks(t.used*h.n),256,0,s>>>(h,t,o,d);
    }
    auto eta=p.draw();
    discharge<<<blocks(A),256,0,s>>>(h,p.x,a,o,eta);
    GPU(cudaGetLastError());
    return o;
}
constexpr int HEADS=ST+F, MOM=HEADS+2*L;
struct Moments {
    E *dirs,*heads,*time,*channels,*tags,*keys,*local;
};
G void causal_pairs(Shape h,Trace x,Coeff o,E* v,E* subtotal){
    int i=gid(),head=i/128,b=head/8,j=i%K;
    E acc{},rev{},total{};
    int col=head%16/2*128+j%128;
    int base=(HEADS+b)*h.m;
    int k=head*h.n;
    for(int t=0;t<h.n;t++){
        int u=t*K+j;
        E l{},r{};
        if(t<h.t){
            int w=x.logical(ROT+b/2*3+2,t*K+col,h.m);
            addto(acc,times(o.key[k+t],w));
            l=num(x.logical(ROT+b/2*3+b%2,u,h.m));
            if(t<h.n/2){
                r=o.query[k+t]*rev+times(o.diag[k+t],w);
                addto(rev,times(o.key[k+h.n-1-t],w));
            }else r=o.query[k+t]*acc;
            addto(total,l*r);
        }
        v[2*(base+u)]=l;v[2*(base+u)+1]=r;
    }
    total=all(total);
    if(!threadIdx.x)subtotal[blockIdx.x]=total;
}
G void energy_pairs(Shape h,Trace x,Moments m,E* v){
    for(int i=gid();i<HEADS*h.m;i+=stride()){
        int b=i/h.m,j=i%h.m,t=j/K;
        E l{},r{};
        if(t<h.t){
            if(b<ST){
                auto& row=x.dirs[b*h.t+t];
                int z=x.logical(b,j,h.m);
                I e=I(row.c)*x.logical(b+ST,j,h.m)+x.logical(b+2*ST,j,h.m)-row.d/2;
                auto q=m.dirs+2*(b*h.t+t);
                l=num(z);r=times(q[0],z)+times(q[1],e);
            }else{
                int g=b-ST,z=x.y[(4*(g/3)+g%3)*h.m+j];
                l=num(z);r=times(m.heads[g*h.t*8+j/128],z);
            }
        }
        v[2*i]=l;v[2*i+1]=r;
    }
}
G void key_tail(Shape h,Moments m,Coeff o,const E* point){
    int head=gid();
    if(head>=A)return;
    E weight=m.tags[2*(HEADS+head/8)+1]*chi(point+7,3,head%8);
    int i=head*h.n;
    E hi{},lo{};
    for(int t=h.n-1;t>=0;t--){
        E u=m.time[t],s=u*o.query[i+t],y;
        if(t>=h.n/2){
            addto(hi,s);y=hi*o.key[i+t];
        }else{
            y=hi*o.key[i+t]+lo*o.key[i+h.n-1-t]+u*o.diag[i+t];
            addto(lo,s);
        }
        m.keys[i+t]=weight*y;
    }
}
inline Moments moments(Program& p,Coeff o){
    auto h=p.h;auto s=p.s;
    Moments m{};
    E* point{};
    {
        Scope tmp(p.a);
        auto v=p.a.get<E>(2*MOM*h.m);
        constexpr int nb=A*128/256;
        auto sums=p.a.get<E>(nb);
        causal_pairs<<<nb,256,0,s>>>(h,p.x,o,v,sums);
        p.total<1>(p.emit(),sums,nb);
        m.dirs=p.draw(2*ST*h.t);
        m.heads=p.draw(F*h.t*8);
        energy_pairs<<<blocks(HEADS*h.m),256,0,s>>>(h,p.x,m,v);
        point=batch<2>(p,v,MOM,h.b+10).point;
    }
    m.time=p.eq(point+10,h.b,h.t);
    m.channels=p.eq(point,10);
    m.local=p.eq(point,7);
    m.tags=p.draw(MOM*2);
    m.keys=p.a.get<E>(A*h.n);
    key_tail<<<blocks(A),256,0,s>>>(h,m,o,point);
    GPU(cudaGetLastError());
    return m;
}
} // namespace q3
