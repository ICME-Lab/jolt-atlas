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
G void prefix_pairs(E* out,E* part,Trace x,Ranges r,Prefix a){
    E acc{};
    for(int i=gid();i<365*M;i+=stride()){
        int plane=i/M,t=i%M/K,j=i%K,k=plane%5*K+j,u=plane/5*T+t;
        const auto& d=x.dirs[u];
        I h=x.read(0,i)+d.delta(k);
        I c=x.ordinary(365,i)+int(x.extra[i])*BASE;
        I w=I(d.beta())*x.wide(WIDE,i)+d.alpha()*c-d.d/2;
        E l=num(w)+times(*a.z,h);
        E b=a.lambda(r,plane,t,j)+times(a.row[u],h)+a.jump(d,k,u);
        out[2*i]=l;out[2*i+1]=b;
        addto(acc,l*b);
    }
    E sum=all(acc);if(!threadIdx.x)part[blockIdx.x]=sum;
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
        auto data=p.a.get<E>(2*365*M),buf=p.a.get<E>(365*M);
        auto part=p.a.get<E>(32768);
        prefix_pairs<<<32768,256,0,s>>>(data,part,p.x,r,a);
        p.total<1>(p.emit(),part,32768);
        point=batch<2>(p,data,365,19,false,buf).point;
        pad_prefix<<<4,256,0,s>>>(data,buf);
        batch<2>(p,data,1,10,true,buf);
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
