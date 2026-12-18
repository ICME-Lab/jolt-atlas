#pragma once
#include "moments.cuh"

namespace q4 {
constexpr int XC=L*12,XR=XC+EMB,XG=XR+EMB,XI=XG+2*NF,XV=XI+EMB,XT=XV+NO;
constexpr int ACTIVE=NF+NO,SEG=4096,ALL=SEG*4,VC=L+2*(L+1);
static_assert(XT==2979&&ACTIVE==972&&MD+L*STRIP<=ALL);
struct Projection{
    E *row,*col,*high,*gamma,*logical,*tags;
    E *stage,*coarse,*value;
    D E at(int tile)const{return *gamma*logical[tile/SEG]*high[tile%SEG];}
};
// Slab 0 ends after the 18th of 19 tiles in layer 26.
D int stream_id(int b){return b/19+(b>=512);}
G void input_rows(Shape h,Test a,Coeff o,const unsigned* request,Bins dst){
    for(int t=gid();t<T;t+=stride()){
        unsigned id=t<h.t?request[t+6]:0;
        if(id<V)dst.put(id,times(*o.eta*a.prefix.suffix[0]*a.prefix.time[t],-(1<<28)));
    }
}
G void coordinates(E* dst,Shape h,Trace x,Ranges r,Coeff o){
    for(int i=gid();i<(VC+1)*H;i+=stride()){
        int d=i/H,k=i%H,ff=(d-L)/2;
        int b=ff==27?512:19*(ff-(ff>27));
        E v{};
        if(d==VC){
            for(int t=h.first();t<h.t;t++)v=v-times(r.time[1][t],x.read(COARSE,idx(t,k)));
        }else{
            int s=d<L?2*d:2*(b/19)+1;
            auto time=d<L?r.time[1]:o.time(2*b+(d-L)%2);
            for(int t=0;t<T;t++)addto(v,times(time[t],x.height(s,idx(t,k))));
        }
        dst[i]=v;
    }
}
// Project the integer results which are still resident. The transpose
// below instead reads each physical tile and its original input.
G void matrix_rows(E* table,E* part,Trace x,Model m,Ranges r,Exact e,
                   Test a,Coeff o,Bins ids,const E* coords){
    E sum{};
    for(int i=gid()/32;i<XT*K;i+=stride()/32){
        int b=i/K,j=i%K;
        E u{},v=ONE,beta=ONE;
        if(b<XC){
            beta=r.plane[REM+b]*r.lane[1][j];
            for(int t=lane();t<T;t+=32){
                int k=t*K+j;
                I raw=I(x.read(Y+b,k))*BASE+x.ordinary(REM+b,k)-32768;
                addto(u,times(r.time[1][t],raw));
            }
            u=warp(u);
        }else if(b<XR){
            beta=i-XC*K<V?r.plane[OUT+b-XC]*r.lane[1][j]:E{};
            u=project(m,(b-XC)*5,j,coords+VC*H);
        }else if(b<XG){
            beta=e.beta[i-XR*K];
            u=project(m,(b-XR)*5,j,e.col);
        }else if(b<XI){
            int k=b-XG;
            beta=o.gate_beta[k*K+j];
            auto data=k%2?x.up:x.gate;
            auto time=o.time(k);
            for(int t=lane();t<T;t+=32)addto(u,times(time[t],data[k/2*M+t*K+j]));
            u=warp(u);
            if(k%2)v=a.down[k/2*K+j];
        }else if(b<XV){
            beta=ids.at(i-XI*K);
            u=project(m,(b-XI)*5,j,a.prefix.channel);
        }else{
            int head=(b-XV)*4+j/128;
            auto w=o.value+head*T;
            for(int t=lane();t<T;t+=32)addto(u,times(w[t],value_at(x,m.c,head,t,j%128)));
            u=warp(u);
            v=a.down[(NF+b-XV)*K+j];
        }
        if(!lane()){
            table[3*i]=u;table[3*i+1]=v;table[3*i+2]=beta;
            addto(sum,u*v*beta);
        }
    }
    sum=all(sum);if(!threadIdx.x)part[blockIdx.x]=sum;
}
G void active_rows(E* active,const E* triples){
    int i=gid();
    E a{},b{};
    if(i<ACTIVE){
        int t=i<NF?XG+2*i+1:XV+i-NF;
        a=triples[3*t]*triples[3*t+2];b=triples[3*t+1];
    }
    active[2*i]=a;active[2*i+1]=b;
}
G void split_reads(E* tags,const E* triples,const E* mask,const E* d,const E* lambda){
    int t=gid();
    if(t>=XT)return;
    int i=t>=XV?NF+t-XV:t>=XG&&t<XI&&(t-XG)%2?(t-XG)/2:-1;
    E beta=triples[3*t+2];
    tags[2*t]=beta*(i<0?mask[1023]:*d*mask[i]);
    tags[2*t+1]=i<0?E{}:*lambda*mask[i];
}
// The physical slot is indexed by group, high tile and low column.
// Unused tiles have zero selector, but remain in the physical opening.
D E select_column(int tile,int j,const E* tags,const E* coords,Exact e,Prefix a){
    int k=tile%5*K+j;
    if(tile<MD){
        int b=tile/5;
        return tags[2*(XC+b)]*coords[VC*H+k]+tags[2*(XR+b)]*e.col[k]+
               tags[2*(XI+b)]*a.channel[k];
    }
    if(tile>=MD+L*STRIP)return {};
    int l=(tile-MD)/STRIP,t=(tile-MD)%STRIP;
    if(t<OM)return tags[2*(l*12+t/5)]*coords[l*H+k];
    if(t<GM)return tags[2*(XV+l*8+(t-OM)/5)+1]*a.channel[k];
    int b=l*19+(t-GM)%95/5;
    if(t>=DM)return tags[2*(XG+2*b+1)+1]*a.channel[k];
    return tags[2*(XG+2*b+(t>=UM))]*coords[(L+2*stream_id(b)+(t>=UM))*H+k];
}
G void matrix_columns(E* data,Model m,const E* row,const E* tags,const E* coords,Exact e,Prefix a){
    for(int i=gid();i<ALL*K;i+=stride()){
        int tile=i/K,j=i%K;
        auto w=m.w+size_t(tile)*TILE+j;
        E v{};
        #pragma unroll 4
        for(int k=0;k<K;k++)addto(v,times(row[k],w[k*K]));
        if(tile>=MD+34*STRIP){
            #pragma unroll 1
            for(int k=0;k<54;k++){
                Edit fix=m.c->edits[k];
                if(fix.pos/TILE==unsigned(tile)&&fix.pos%K==unsigned(j))
                    addto(v,times(row[fix.pos/K%K],fix.delta));
            }
        }
        data[2*i]=v;
        data[2*i+1]=select_column(tile,j,tags,coords,e,a);
    }
}
G void opened_tiles(E* out,const E* pairs,const Constants* c,Projection q,E* point,const E* x,const E* y){
    int i=threadIdx.x;
    if(i<30)point[i]=i<9?x[i]:i<18?y[i-9]:x[i-9];
    if(i>=4)return;
    E v=pairs[2*i];q.logical[i]=v;
    for(int k=0;k<54;k++){
        auto f=c->edits[k];
        int tile=f.pos/TILE;
        if(tile/SEG==i)v=v-times(q.high[tile%SEG]*q.row[f.pos/K%K]*q.col[f.pos%K],f.delta);
    }
    out[i]=v;
}
G void project_inputs(Projection q,Shape h,Ranges r,Coeff o){
    for(int i=gid();i<ST*5*T;i+=stride()){
        int s=i/(5*T),j=i/T%5,t=i%T,l=s/2;
        E acc{};
        if(s==ST-1){
            if(t>=h.first()&&t<h.t){
                for(int b=0;b<EMB;b++)addto(acc,q.at(b*5+j)*q.tags[2*(XC+b)]);
                acc=neg(acc*r.time[1][t]);
            }
            q.coarse[j*T+t]=acc;
            acc={};
        }else if(!(s%2)){
            for(int b=0;b<12;b++)addto(acc,q.at(MD+l*STRIP+5*b+j)*q.tags[2*(12*l+b)]);
            acc=acc*r.time[1][t];
        }else{
            for(int b=l*19;b<l*19+19;b++){
                int tile=ff_tile(b)+j;
                addto(acc,q.at(tile+GM)*q.tags[2*(XG+2*b)]*o.time(2*b)[t]);
                addto(acc,q.at(tile+UM)*q.tags[2*(XG+2*b+1)]*o.time(2*b+1)[t]);
            }
        }
        q.stage[i]=acc;
    }
}
G void project_values(Projection q,Coeff o,const Constants* c){
    for(int i=gid();i<A*T;i+=stride()){
        int head=i/T,l=head/32;
        q.value[i]=times(*q.gamma*q.high[SEG-1]*q.col[K-1]*q.tags[2*(XV+head/4)]*o.value[i],
                          1<<c->exp[l][40+head%32/4]);
    }
}
inline Projection matrix(Program& p,Ranges r,Exact e,Test a,Coeff o,bool single,Query* query){
    auto s=p.s;
    Projection q{};
    q.tags=p.a.get<E>(2*XT);q.logical=p.a.get<E>(4);
    auto point=p.a.get<E>(30),values=p.emit(1);
    {
        Scope tmp(p.a);
        auto input=empty(p,PAD,single);
        input_rows<<<4,256,0,s>>>(p.h,a,o,p.request,input);
        auto coords=p.a.get<E>((VC+1)*H);
        coordinates<<<blocks((VC+1)*H),256,0,s>>>(coords,p.h,p.x,r,o);
        auto table=p.a.get<E>(3*XT*K),buf=p.a.get<E>(3*XT*K/2),part=p.a.get<E>(32768);
        matrix_rows<<<32768,256,0,s>>>(table,part,p.x,p.model,r,e,a,o,input,coords);
        p.total<1>(values,part,32768);
        auto row=batch<3>(p,table,XT,9,false,buf).point;
        q.row=p.eq(row,9);
        active_rows<<<4,256,0,s>>>(table,buf);
        auto u=batch<2>(p,table,1,10,false);
        auto d=p.emit();copy(p,d,table+1,1);
        auto lambda=p.draw();auto mask=p.eq(u.point,10);
        split_reads<<<blocks(XT),256,0,s>>>(q.tags,buf,mask,d,lambda);
        auto data=p.a.get<E>(2*ALL*K),scratch=p.a.get<E>(ALL*K);
        matrix_columns<<<32768,256,0,s>>>(data,p.model,q.row,q.tags,coords,e,a.prefix);
        auto col=batch<2>(p,data,4,21,false,scratch).point;
        q.col=p.eq(col,9);q.high=p.eq(col+9,12);
        values=p.emit(4);
        opened_tiles<<<1,32,0,s>>>(values,scratch,p.model.c,q,point,col,row);
        q.gamma=p.draw();
    }
    for(int i=0;i<4;i++)query[i]={point,values+i};
    q.col=p.eq(point,9);q.row=p.eq(point+9,9);q.high=p.eq(point+18,12);
    q.stage=p.a.get<E>(ST*5*T);q.coarse=p.a.get<E>(5*T);q.value=p.a.get<E>(A*T);
    project_inputs<<<blocks(ST*5*T),256,0,s>>>(q,p.h,r,o);
    project_values<<<blocks(A*T),256,0,s>>>(q,o,p.model.c);
    GPU(cudaGetLastError());
    return q;
}
} // namespace q4
