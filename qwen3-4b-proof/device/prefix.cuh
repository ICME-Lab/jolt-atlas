#pragma once
#include "sumcheck.cuh"

namespace q4 {
// F5482–F5485. Only one factor contains the uncommitted Q40 state.
// Each projection is fixed before any challenge used to combine it.
struct Prefix {
    const E *z;
    E *row;
    E *inv;
    const E *time,*channel,*level,*rho;
    E *suffix;
    D E lambda(Ranges r,int i,int t,int j)const{
        return (r.plane[WIDE+i]+r.plane[WIDE+365+i])*inv[i/5*T+t]*r.lane[1][j];
    }
    D E jump(const Dir& d,int j,int u)const{
        for(int i=0;i<d.nj;i++)if(j==d.j[i])return times(row[ST*T+u],2*d.v[i]);
        return {};
    }
};
G void divided(Prefix a,Ranges r,Trace x,Mail* m,const E* eq){
    for(int u=gid();u<ROWS;u+=stride()){
        a.inv[u]=r.time[1][u%T]*reciprocal(num(x.dirs[u].beta()),&m->err);
        a.row[u]=a.z[1]*eq[u];a.row[ROWS+u]=a.z[2]*eq[u];
    }
}
D void prefix_pair_at(int i,Trace x,Ranges r,Prefix a,E& l,E& b){
    int plane=i/M,t=i%M/K,j=i%K,k=plane%5*K+j,u=plane/5*T+t;
    const auto& d=x.dirs[u];
    I h=x.read(0,i)+d.delta(k);
    I c=x.ordinary(365,i)+int(x.extra[i])*BASE;
    I w=I(d.beta())*x.wide(WIDE,i)+d.alpha()*c-d.d/2;
    l=num(w)+times(*a.z,h);
    b=a.lambda(r,plane,t,j)+times(a.row[u],h)+a.jump(d,k,u);
}
G void prefix_round0(E* part_init,E* part_r0,Trace x,Ranges r,Prefix a){
    E v[3]{};
    for(int i=gid();i<365*(M/2);i+=stride()){
        E l0,b0,l1,b1;
        prefix_pair_at(2*i,x,r,a,l0,b0);
        prefix_pair_at(2*i+1,x,r,a,l1,b1);
        E x0=l0*b0,x1=l1*b1,z=(l1-l0)*(b1-b0);
        addto(v[0],x0+x1);addto(v[1],x0);addto(v[2],z);
    }
    __shared__ E reduced[3];
    sums(v,reduced);
    if(!threadIdx.x){
        part_init[blockIdx.x]=reduced[0];
        part_r0[2*blockIdx.x]=reduced[1];
        part_r0[2*blockIdx.x+1]=reduced[2];
    }
}
G void prefix_fold0(E* out,Trace x,Ranges r,Prefix a,const E* coin){
    E c=*coin;
    for(int i=gid();i<365*(M/2);i+=stride()){
        E l0,b0,l1,b1;
        prefix_pair_at(2*i,x,r,a,l0,b0);
        prefix_pair_at(2*i+1,x,r,a,l1,b1);
        out[2*i]=fold(l0,l1,c);
        out[2*i+1]=fold(b0,b1,c);
    }
}
G void pad_prefix(E* out,const E* in){
    int i=gid(),s=i/8,j=i%8;
    for(int a=0;a<2;a++)out[2*i+a]=s<ST&&j<5?in[2*(s*5+j)+a]:E{};
}
G void extend(E* out,const E* q,int low,int active){
    int i=gid();
    if(i<active)out[i]=chi(q,9,i%K)*chi(q+low,3,i/K);
}
G void suffix(Prefix a){
    E acc{};
    for(int i=ST-1;i>=0;i--){addto(acc,a.level[i]);a.suffix[i]=acc;}
}
inline Prefix directions(Program& p,Ranges r){
    Prefix a{p.draw(20),p.a.get<E>(2*ROWS),p.a.get<E>(ST*T),nullptr,nullptr,nullptr,nullptr,nullptr};
    auto s=p.s;
    {
        Scope tmp(p.a);
        auto q=p.eq(a.z+3,17);
        divided<<<blocks(ST*T),256,0,s>>>(a,r,p.x,p.mail,q);
    }
    E* point;
    {
        Scope tmp(p.a);
        auto part_init=p.a.get<E>(32768);
        auto part_r0=p.a.get<E>(2*32768);
        prefix_round0<<<32768,256,0,s>>>(part_init,part_r0,p.x,r,a);
        p.total<1>(p.emit(),part_init,32768);
        point=p.coins+p.nc;
        p.total<2>(p.emit(2),part_r0,32768);
        auto coin0=p.draw();
        auto data=p.a.get<E>(365*M),buf=p.a.get<E>(365*(M/2));
        prefix_fold0<<<32768,256,0,s>>>(data,p.x,r,a,coin0);
        batch<2>(p,data,365,18,false,buf);
        pad_prefix<<<4,256,0,s>>>(buf,data);
        batch<2>(p,buf,1,10,true,data);
    }
    a.rho=p.draw();
    a.time=p.eq(point+9,10);
    auto channel=p.a.get<E>(H);
    extend<<<blocks(H),256,0,s>>>(channel,point,19,H);
    a.channel=channel;a.level=p.eq(point+22,7,ST);
    a.suffix=p.a.get<E>(ST);suffix<<<1,1,0,s>>>(a);
    return a;
}
} // namespace q4
