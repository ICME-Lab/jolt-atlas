#pragma once
#include "core.cuh"

namespace q4 {
constexpr Z EPS=Z(H)*EPS_FACTOR*(Z(1)<<48);
D I rd(I x,I d){ I y=x+d/2;return y>=0?y/d:-1-((-1-y)/d); }
D Z sq(I x){return Z(x)*x;}
D I rootfloor(Z x){
    I r=I(sqrt(double(x)));
    while(sq(r)>x)--r;
    while(sq(r+1)<=x)++r;
    return r;
}
D I maxw(I x){
    #pragma unroll
    for(int j=16;j;j>>=1)x=max(x,down(x,j));
    return x;
}
D I maxblock(I x){
    __shared__ I w[32];
    x=maxw(x);
    __syncthreads();
    if(!lane())w[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        I v=maxw(threadIdx.x<blockDim.x/32?w[lane()]:INT64_MIN);
        if(!threadIdx.x)w[0]=v;
    }
    __syncthreads();
    return w[0];
}

struct Ladder {I d,a;int k,c;};
D Ladder ladder(I t){
    if(t<=BASE)return {BASE,0,0,0};
    int k=64-__clzll((t-1)>>16);
    I step=(I(1)<<k)-1,left=(I(BASE)<<k)/2;
    I first=(left-BASE+step-1)/step+1;
    I c=max(first,(t-BASE+step-1)/step),d=BASE+step*c;
    return {d,c==first?left:d-step,k,int(c)};
}

// Hold one Q40 row per block. The lower bracket is necessary even at
// maximal rounding loss. Advance one ladder point at a time until it passes.
template<bool proof> G void direction(int stage,Trace x,const I* state,double* hv,Mail* m){
    int t=blockIdx.x,j=threadIdx.x,base=t*H;
    I v[5];Z total=0;
    #pragma unroll
    for(int l=0;l<5;l++){
        I z=state[base+l*K+j];
        if(z<=-(I(1)<<57)||z>=(I(1)<<57)){bad(&m->err,2);z=0;}
        v[l]=z;total+=sq(z);
    }
    Z sum=EPS+all(total);
    const I radius=(stage&1)?256:1024;
    const I r2=radius*radius*H;
    __shared__ Ladder plan;
    I q[5],norm=0,cross=0;
    Ladder p{};
    #pragma unroll 1
    for(int attempt=0;attempt<64;attempt++){
        if(!j){
            I low=attempt?p.d+1:rootfloor((sum-1)/(r2+H/4))+1;
            auto d=ladder(low);
            if(d.d>=(I(1)<<40)){bad(&m->err,3);d={BASE,0,0,0};}
            plan=d;
        }
        __syncthreads();
        p=plan;
        norm=cross=0;
        #pragma unroll
        for(int a=0;a<5;a++){
            I y=rd(v[a],p.d);
            if(y < -52000 || y>52000){bad(&m->err,4);y=0;}
            q[a]=y;
            norm+=y*y;cross+=y*(v[a]-p.d*y);
        }
        norm=all(norm);
        cross=all(cross);
        Z score=sq(p.d)*(Z(norm)-r2)+2*Z(p.d)*cross+EPS;
        if(score<=0)break;
        if(attempt==63 && !j)bad(&m->err,5);
    }
    if(norm>((stage&1)?168428799LL:2686977279LL))bad(&m->err,6);
    if(hv){
        #pragma unroll
        for(int a=0;a<5;a++)hv[base+a*K+j]=double(q[a]);
    }
    if constexpr(!proof)return;
    auto& dir=x.dirs[stage*T+t];
    Z prev=2*Z(p.a)*(Z(p.d)*norm+cross)-sq(p.a)*(Z(norm)+r2)+EPS;
    __shared__ int tag[H];
    int dif[5]{};
    I improve=0;
    #pragma unroll
    for(int a=0;a<5;a++){
        int col=a*K+j,i=a*M+t*K+j;
        I y=q[a],w=v[a]-p.d*y+p.d/2;
        I u=p.c?min(w/p.c,(I(1)<<p.k)-1):0,lo=w-u*p.c;
        int shift=max(0,p.k-20),mask=(1<<shift)-1;
        int C=p.k<=20?int(lo):int(u)>>shift;
        int V0=p.k<=20?int(u):int(lo)+int(u&mask)*p.c;
        int width=p.k<=20?1<<p.k:BASE+mask*p.c;
        if(C<0||C>=RAD||V0<0||V0>=width||width>RAD||w<0||w>=p.d)bad(&m->err,7);
        tag[col]=y<-32768?-(col+1):y>=32768?col+1:0;
        x.set(stage*5,i,W(y+32768));
        x.set(365+stage*5,i,W(C));
        x.extra[stage*5*M+i]=B(C>>16);
        x.set_wide(WIDE+stage*5,i,V0);
        x.set_wide(WIDE+365+stage*5,i,V0+RAD-width);
        if(prev<=0&&p.a){
            int b=int(rd(v[a],p.a)-y);
            if(b < -2 || b>2)bad(&m->err,8);
            dif[a]=b;improve+=2*b*(v[a]-p.a*y)-p.a*b*b;
        }
    }
    __syncthreads();
    if(!j){
        dir.d=p.d;dir.a=p.a;dir.c=p.c;dir.k=p.k;dir.norm=unsigned(norm);dir.cross=cross;
        dir.nj=0;dir.improve=0;dir.edit[0]=dir.edit[1]=0;
    }
    int n=0;
    for(int a=0;a<5;a++)n+=tag[a*K+j]!=0;
    if(__syncthreads_or(n)){
        if(!j){
            int count=0;
            for(int col=0;col<H;col++)if(tag[col]){
                if(count<2)dir.edit[count]=tag[col];
                else bad(&m->err,9);
                ++count;
            }
        }
        __syncthreads();
    }
    if(prev<=0){
        for(int a=0;a<5;a++)tag[a*K+j]=dif[a];
        improve=all(improve);
        if(!j){
            int count=0;
            for(int col=0;col<H;col++)if(tag[col]){
                if(count<64){dir.j[count]=W(col);dir.v[count]=int8_t(tag[col]);}
                ++count;
            }
            if(count>64||prev+p.a*Z(improve)<=0)bad(&m->err,10);
            dir.nj=min(count,64);dir.improve=improve;
        }
    }
}
G void bank_indices(Trace x,Mail* m){
    int tally=0;
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage tmp;
    for(int row=threadIdx.x;row<ST*T;row+=256){
        int high=x.dirs[row].k>20,prefix,count;
        Scan(tmp).ExclusiveSum(high,prefix,count);
        x.dirs[row].bank=high?tally+prefix:-1;
        tally+=count;
        __syncthreads();
    }
    if(tally>2*T && !threadIdx.x)bad(&m->err,11);
}
G void bank_pack(Trace x){
    for(int row=blockIdx.x;row<ST*T;row+=gridDim.x){
        int b=x.dirs[row].bank;
        if(b<0||b>=T*2)continue;
        for(int a=0;a<5;a++){
            int i=(row/T*5+a)*M+row%T*K+threadIdx.x;
            int dst=(b/T*5+a)*M+b%T*K+threadIdx.x;
            int e=x.extra[i];
            x.set(BANK,dst,W(e));
            x.set(RBANK,dst,W(e+BASE-16));
        }
    }
}
D Head denominator(I norm,Mail* m){
    I z=rootfloor(32*Z(norm)+4295)*128;
    if(z<BASE)return {z/128,z,0,1};
    if(z>1+65535*32768LL){bad(&m->err,12);z=BASE;}
    I q=max(I(1),(z-2)/(BASE-1));
    for(int s=1;s<=8;s*=2)q|=q>>s;
    I c=(z-BASE+q-1)/(2*q);
    return {z/128,BASE+(2*c+1)*q,int(2*c+1),int(q+1)};
}
// F4207-F4215. No head label is serialized. The first twelve are physical.
D void head_words(Head head,I norm,W* out,int pitch){
    I H=2*head.root,q=head.upper-1,s=q==0,v=32768/head.upper;
    I b=head.stride/2,r=head.d-64*H,z=s*64*H;
    I left=32*norm+4295-head.root*head.root,right=H-left;
    I lower=128*H-((q+1-s)*65535+2*(1-s)),upper=(q+1)*65535+1-s-64*H;
    I words[15]={left,left>>16,right,right>>16,lower>>16,upper>>16,
                 b,r,q,v,s,z,lower,upper,2*q-1+s-r};
    #pragma unroll
    for(int k=0;k<15;k++)out[k*pitch]=W(words[k]);
}

D int mass(const Constants* c,I gap){return gap<0?4097:gap<GAP?c->mass[gap]:0;}
D I mul_phase(const Constants* c,int l,int head,int t,int j,I y,I mate){
    auto gain=c->head[l][head>=32];
    return y*gain[j]*c->phase[0][t][j%64]+mate*gain[j^64]*c->phase[1][t][j%64]*(j<64?-1:1);
}
D void shift_row(const Constants* c,I (&obs)[4],int t,Row& row,Mail* m){
    I mx=INT64_MIN;
    #pragma unroll
    for(int a=0;a<4;a++)mx=max(mx,obs[a]);
    I top=maxblock(mx),lo=top-1,hi=top+32768;
    while(hi>lo+1){
        I mid=lo+(hi-lo)/2,w=0;
        #pragma unroll
        for(int a=0;a<4;a++)w+=mass(c,mid-obs[a]);
        w=all(w);
        if(w>MASS)lo=mid;else hi=mid;
    }
    I total=0,prev=0;
    for(int a=0;a<4;a++){total+=mass(c,hi-obs[a]);prev+=mass(c,lo-obs[a]);}
    total=all(total);
    prev=all(prev);
    if(hi<INT32_MIN||hi>INT32_MAX||total>MASS||prev<=MASS||prev-MASS-1>=BASE)bad(&m->err,14);
    row={int(hi),int(total),int(prev)};
}
} // namespace q4
