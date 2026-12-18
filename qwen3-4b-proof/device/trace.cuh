#pragma once
#include "matrix.cuh"

namespace q4 {
constexpr int NSIGNED=1<<30;
struct Forms {
    Ranges r; Prefix a; Exact e; Test test; Coeff o; Moments m; Projection q;
};
D int slot(int i){return 2*(i/4)+(i&1)+((i&2)?NSIGNED/2:0);}
G void state_columns(E* table,Trace x,Shape h,const Constants* c,Forms f){
    auto a=f.a;auto r=f.r;auto q=f.q;
    for(int i=gid();i<365*M;i+=stride()){
        int p=i/M,s=p/5,j=i%K,t=i%M/K,k=p%5*K+j,u=s*T+t;
        const auto& d=x.dirs[u];
        E lam=a.lambda(r,p,t,j);
        E channel=a.channel[k],w=a.level[s]*a.time[t]*channel;
        E v=r.at(p,t,j)-*a.z*lam+*a.rho*w*a.row[u];
        addto(v,a.jump(d,k,u)*(num(d.d-d.a)-*a.z));
        addto(v,*f.o.eta*w*(num(d.d)-*a.z));
        addto(v,q.stage[p*T+t]*q.col[j]);
        if(s==ST-1&&t>=h.first()&&t<h.t)addto(v,times(f.e.y(t)*f.e.col[k],c->gain[k]));
        table[slot(i)]=v;
        table[slot(365*M+i)]=r.at(365+p,t,j)-times(lam,d.alpha());
    }
}
G void scatter_bank(E* table,Trace x,Ranges r,Prefix a){
    for(int u=blockIdx.x;u<ST*T;u+=gridDim.x){
        int b=x.dirs[u].bank;
        if(b<0||b>=2*T)continue;
        int j=threadIdx.x;
        for(int k=0;k<5;k++){
            int p=b/T*5+k,t=b%T;
            E v=r.at(RBANK+p,t,j)-times(a.lambda(r,u/T*5+k,u%T,j),I(BASE)*x.dirs[u].alpha());
            table[slot((BANK+p)*M+t*K+j)]=r.at(BANK+p,t,j)+v;
        }
    }
}
G void key_suffix(Coeff o,Moments m){
    int head=gid();
    if(head>=A)return;
    E hi{},lo{};
    for(int t=T-1;t>=0;t--){
        int i=head*T+t;
        E x=m.time[t]*o.query[i];
        if(t>=T/2){addto(hi,x);o.wq[i]=hi*o.key[i];}
        else{
            o.wq[i]=hi*o.key[i]+lo*o.key[head*T+T-1-t]+m.time[t]*o.diag[i];
            addto(lo,x);
        }
    }
}
// F5491. Each numerator coefficient is returned to the original
// component and its signed partner with the public phase.
G void rotation_columns(E* table,const Constants* c,Forms f){
    auto r=f.r;auto m=f.m;
    for(int i=gid();i<NMOM*M;i+=stride()){
        int p=i/M,l=p/10,b=p%10,t=i%M/K,k=i%K,j=p*4+k/128,h=j%40;
        int y=12*l+b;
        int unit=b<8?8*l+b:NQUERY+2*l+b-8;
        E test=m.time[t],w=test*m.lane[k]*m.plane[unit];
        E s=test*m.right(j,2),d=test*m.right(j,3),step=test*m.right(j,4),z=test*m.right(j,5);
        E u=r.plane[LOW+p]*r.time[1][t],v=r.plane[AUX+p]*r.time[0][t];
        E a=u*r.lane[1][k],e=v*r.lane[0][k];
        E aux=(ONE-s)*(a+e)+times(a*(z-d-step),INV_RADIX);
        table[slot(AUX*M+i)]=aux;
        E input=a+s*e,partner=u*r.lane[1][k^64]+s*v*r.lane[0][k^64];
        int power=c->exp[l][h];
        I gain=I(c->head[l][b>=8][k%128])*(1<<power);
        E coef=r.at(Y+y,t,k)-times(r.at(REM+y,t,k),BASE);
        addto(coef,times(input,gain*c->phase[0][t][k%64]));
        addto(coef,times(partner,gain*c->phase[1][t][k%64]*(k%128<64?1:-1)));
        addto(coef,w*(m.mix[0]-times(m.mix[1]*(*m.z)*m.scale(j,t,0),I(128)<<(2*power))));
        table[slot((Y+y)*M+i%M)]=coef;
        E rot=r.at(ROT+p,t,k)-d*a-z*e;
        if(b<8)addto(rot,m.mix[0]*(*m.z)*w);
        else{
            int q=l*8+(b-8)*4+k/128;
            E acc{};
            #pragma unroll
            for(int v=0;v<4;v++)addto(acc,f.o.wq[(4*q+v)*T+t]*m.lane[128*v+k%128]);
            addto(rot,m.mix[1]*m.plane[q]*acc);
        }
        table[slot(ROT*M+i)]=rot;
    }
}
G void value_columns(E* table,Forms f){
    auto q=f.q;auto r=f.r;
    for(int i=gid();i<L*2*M;i+=stride()){
        int k=i%K,y=i/(2*M)*12+10+i/M%2,t=i%M/K,b=i/M*4+k/128;
        E v=r.at(Y+y,t,k)-times(r.at(REM+y,t,k),BASE);
        #pragma unroll
        for(int a=0;a<4;a++)addto(v,q.row[128*a+k%128]*q.value[(b*4+a)*T+t]);
        table[slot((Y+y)*M+i%M)]=v;
    }
}
G void head_columns(E* table,Forms f){
    auto r=f.r;auto m=f.m;
    for(int i=gid();i<3*M;i+=stride()){
        int p=i/M,t=i%M/K,k=i%K,j=p*K+k;
        E w[12]{};
        if(j<YH){
            E a=r.at(RHEAD+p,t,k),b=r.at(RHEAD+3+p,t,k),c=r.at(RHEAD+6+p,t,k);
            E x[7],e[7],v[7];
            #pragma unroll
            for(int z=0;z<7;z++){
                x[z]=m.time[t]*m.left(j,z);e[z]=m.time[t]*m.right(j,z);v[z]=m.scale(j,t,z);
            }
            E h=times(a,128)-times(b,64)+x[0]+e[0]*v[0]-times(e[2]*v[5],64)+times(x[3],64);
            E y=x[4]-e[1]*v[6];
            w[0]=h+x[6];w[1]=times(w[0],BASE);w[2]=h;w[3]=times(h,BASE);
            w[4]=times(a,-BASE);w[5]=times(b,-BASE);
            w[6]=y+y+e[2]*v[4];w[7]=x[3]-c;
            w[8]=times(b-a,65535)+c+c+x[1];w[9]=e[1]*v[1];
            w[10]=times(a,65537)-b+c+x[2]+e[1]*v[3]+e[2]*v[2]-y;
            w[11]=x[5];
        }
        #pragma unroll
        for(int b=0;b<12;b++)table[slot((HEAD+3*b)*M+i)]=w[b]+r.at(HEAD+3*b+p,t,k);
    }
}
G void tail_columns(E* table,Shape h,Trace x,Forms f){
    auto r=f.r;auto q=f.q;
    for(int i=gid();i<(CNT-ATT)*M;i+=stride()){
        int p=ATT+i/M,t=i%M/K,k=i%K;
        E v=r.at(p,t,k);
        if(p<COARSE){
            int a=(p-ATT)/3,j=(p-ATT)%3*K+k;
            if(j<A){
                if(a<2)addto(v,times(f.o.shift[j*T+t],a==0?1:BASE));
                else addto(v,times(*f.o.eta*f.test.tags(j,t)[a-2],a==2?-1:1));
            }
        }else if(p<BANK){
            int b=p-COARSE;
            addto(v,q.coarse[b*T+t]*q.col[k]);
            if(t>=h.first()&&t<h.t)addto(v,f.e.q(t,I(x.screen[t].step)*8192)*f.e.col[b*K+k]);
        }else if(p==EXT){
            int plane=t/32,j=t%32*K+k;
            if(plane==29)v={};
            if(plane==28)v=v-r.at(EXT,t+32,k);
            auto col=f.o.column;
            auto u=col.point;
            E g=*col.g*chi(u+18,7,122)*chi(u,14,j);
            if(plane<26){
                E w=g*chi(u+14,4,plane%13+2);
                addto(v,times(w,plane<13?-1:-BASE));
            }else if(plane<29){
                E w=g*chi(u+14,4,15);
                if(plane==28)addto(v,w);
                else{
                    E lab=*col.rho*col.alpha[31]*(*f.test.z)*chi(col.r+14,4,15)*chi(col.r,14,j);
                    addto(v,times(times(w,1024)+lab,plane==26?1:BASE));
                }
            }
        }
        table[slot(ATT*M+i)]=v;
    }
}
template<int WIDTH> G void digit_columns(E* table,Ranges r,const E* col,const E* upper){
    constexpr int n=32<<WIDTH,j=WIDTH==16?0:1;
    for(int i=gid();i<n;i+=stride()){
        E h=fold(r.poles[1],r.poles[3],r.count[j][WIDTH+5]);
        E key=num(i&((1<<WIDTH)-1))+(j?MARK:E{});
        table[slot(CNT*M+j*NDIG+i)]=r.tag[j]*col[i%K]*upper[i/K]*(h-key);
    }
}
template<int WIDTH> void digits(Program& p,Ranges r,E* data){
    auto point=r.count[WIDTH==16?0:1];
    auto col=p.eq(point,9);auto row=p.eq(point+9,WIDTH+5-9);
    digit_columns<WIDTH><<<blocks(32<<WIDTH),256,0,p.s>>>(data,r,col,row);
}
// F3979-F3984. Each thread owns the two disjoint halves of one quartet.
G void start_trace(const S* source,const E* weight,E* parts){
    E sum[2]{};
    for(int i=gid();i<NSIGNED/2;i+=stride()){
        int j=2*i,k=slot(j);
        I a=source[j],b=source[j+1];
        E l=weight[k],q=weight[k+1];
        addto(sum[0],times(l,a));addto(sum[1],times(q-l,b-a));
    }
    sums(sum,parts+2*blockIdx.x);
}
G void quartets(const S* source,E* table,E* partial,const E* r){
    E sum[2]{};
    for(int i=gid();i<NSIGNED/4;i+=stride()){
        int j=4*i;E v[4];
        #pragma unroll
        for(int b=0;b<2;b++){
            int k=2*i+b*(NSIGNED/2);
            I l=source[j+2*b],u=source[j+2*b+1];
            v[2*b]=num(l)+times(*r,u-l);
            v[2*b+1]=fold(table[k],table[k+1],*r);
            table[k]=v[2*b];table[k+1]=v[2*b+1];
        }
        addto(sum[0],v[0]*v[1]);
        addto(sum[1],(v[2]-v[0])*(v[3]-v[1]));
    }
    sums(sum,partial+2*blockIdx.x);
}
G void two_halves(E* table,const E* r){
    for(int i=gid();i<NSIGNED/2;i+=stride())table[i]=fold(table[i],table[i+NSIGNED/2],*r);
}
inline Query trace_end(Program& p,Forms f,const S* src){
    Scope tmp(p.a);
    auto s=p.s;auto table=p.a.get<E>(NSIGNED);
    state_columns<<<32768,256,0,s>>>(table,p.x,p.h,p.model.c,f);
    key_suffix<<<blocks(A),256,0,s>>>(f.o,f.m);
    rotation_columns<<<32768,256,0,s>>>(table,p.model.c,f);
    value_columns<<<32768,256,0,s>>>(table,f);
    head_columns<<<32768,256,0,s>>>(table,f);
    tail_columns<<<32768,256,0,s>>>(table,p.h,p.x,f);
    scatter_bank<<<8192,K,0,s>>>(table,p.x,f.r,f.a);
    digits<16>(p,f.r,table);digits<20>(p,f.r,table);
    for(int k=0;k<2;k++)
        GPU(cudaMemsetAsync(table+(NSIGNED/2)*k+(CNT+68)*M/2,0,sizeof(E)*((2048-CNT-68)*M/2),s));
    auto parts=p.a.get<E>(2*32768);
    start_trace<<<32768,256,0,s>>>(src,table,parts);
    p.total<2>(p.emit(2),parts,32768);
    auto point=p.draw();
    quartets<<<32768,256,0,s>>>(src,table,parts,point);
    p.total<2>(p.emit(2),parts,32768);
    two_halves<<<32768,256,0,s>>>(table,p.draw());
    batch<2>(p,table,1,28,false,table+NSIGNED/2);
    auto value=p.emit();copy(p,value,table,1);
    GPU(cudaGetLastError());
    return {point,value};
}
} // namespace q4
