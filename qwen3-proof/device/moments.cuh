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
// The logical trace carries a bias outside live rows. Moment products
// are masked independently and use zero for both operands there.
template<bool Moment> D I integer_at(Shape h,Trace x,int id,int pos){
    if constexpr(Moment){
        if(pos>=h.t*K)return 0;
        if(id<ST)return x.logical(id,pos,h.m);
        if(id<HEADS){
            int g=id-ST;
            return x.y[(4*(g/3)+g%3)*h.m+pos];
        }
        int b=id-HEADS;
        return x.logical(ROT+b/2*3+b%2,pos,h.m);
    }
    if(pos<h.t*K)return I(x.logical(id,pos,h.m));
    return (id>=ST&&id<Y)||id>=HIGH?32768:0;
}
D int coefficient_slot(int count,int i){
    return 2*(i/4)+(i&1)+((i&2)?count/2:0);
}
D int trace_slot(Shape h,int i){
    return h.compact?coefficient_slot(PLANES*h.m,i):i;
}
template<bool Moment,bool Fold> G void integer_start(Shape h,Trace x,const E* weight,E* out,const E* r){
    E sum[2]{};
    for(int i=gid();i<(Moment?MOM:PLANES)*h.m/2;i+=stride()){
        int j=2*i,id=j/h.m,pos=j%h.m;
        I a=integer_at<Moment>(h,x,id,pos),b=integer_at<Moment>(h,x,id,pos+1);
        int k=Moment?coefficient_slot(MOM*h.m,j):trace_slot(h,j);
        E l=weight[k],q=weight[k+1];
        if constexpr(Fold){
            out[j]=num(a)+times(*r,b-a);out[j+1]=fold(l,q,*r);
        }else{
            addto(sum[0],times(l,a));addto(sum[1],times(q-l,b-a));
        }
    }
    if constexpr(!Fold)sums(sum,out+2*blockIdx.x);
}
// F3979-F3984. Each thread owns logical quartet i. It replaces both
// coefficient pairs only after reading them and forms the next message.
template<bool Moment> G void quartet_fold(Shape h,Trace x,E* table,E* partial,const E* r){
    int half=(Moment?MOM:PLANES)*h.m/2;
    E sum[2]{};
    for(int i=gid();i<half/2;i+=stride()){
        int j=4*i,id=j/h.m,pos=j%h.m;
        E v[4];
        #pragma unroll
        for(int b=0;b<2;b++){
            int k=2*i+b*half;
            I l=integer_at<Moment>(h,x,id,pos+2*b),u=integer_at<Moment>(h,x,id,pos+2*b+1);
            v[2*b]=num(l)+times(*r,u-l);
            v[2*b+1]=fold(table[k],table[k+1],*r);
            table[k]=v[2*b];table[k+1]=v[2*b+1];
        }
        addto(sum[0],v[0]*v[1]);
        addto(sum[1],(v[2]-v[0])*(v[3]-v[1]));
    }
    sums(sum,partial+2*blockIdx.x);
}
G void compact_half(E* table,int n,const E* r){
    for(int i=gid();i<n;i+=stride())table[i]=fold(table[i],table[i+n],*r);
}
template<bool Moment> inline void compact_product(Program& p,E* table){
    Scope tmp(p.a);
    constexpr int cols=Moment?MOM:PLANES;
    int n=cols*p.h.m/2,grid=blocks(n),g=blocks(n/2);
    auto part=p.a.get<E>(2*grid);
    integer_start<Moment,false><<<grid,256,0,p.s>>>(p.h,p.x,table,part,nullptr);
    p.total<2>(p.emit(2),part,grid);
    quartet_fold<Moment><<<g,256,0,p.s>>>(p.h,p.x,table,part,p.draw());
    p.total<2>(p.emit(2),part,g);
    compact_half<<<grid,256,0,p.s>>>(table,n,p.draw());
    batch<2>(p,table,cols,p.h.b+8,true,table+n);
}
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
        if(h.thin)v[coefficient_slot(MOM*h.m,base+u)]=r;
        else{v[2*(base+u)]=l;v[2*(base+u)+1]=r;}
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
        if(h.thin)v[coefficient_slot(MOM*h.m,i)]=r;
        else{v[2*i]=l;v[2*i+1]=r;}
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
        auto v=p.a.get<E>((h.thin?1:2)*MOM*h.m);
        constexpr int nb=A*128/256;
        auto sums=p.a.get<E>(nb);
        causal_pairs<<<nb,256,0,s>>>(h,p.x,o,v,sums);
        p.total<1>(p.emit(),sums,nb);
        m.dirs=p.draw(2*ST*h.t);
        m.heads=p.draw(F*h.t*8);
        energy_pairs<<<blocks(HEADS*h.m),256,0,s>>>(h,p.x,m,v);
        point=p.coins+p.nc;
        if(h.thin)compact_product<true>(p,v);
        else batch<2>(p,v,MOM,h.b+10);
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
