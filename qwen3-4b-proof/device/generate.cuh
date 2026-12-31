#pragma once
#include "inference.cuh"

// Optional deterministic test generator. These kernels run once per source.
// They never contribute any value to a proof except through public token IDs.
namespace q4 {
struct Step {
    U32 position, prompt, ids[T+1];
    Mail mail;
    I state[H];
    alignas(16) double h[H];
    I proj[2*F], product[F], logits[PAD];
    I parts[H*76];
    alignas(8) S rotated[4096],keys[L][T][1024];
    int values[L][T][1024];
    I attention[32][T];
};
G void begin_token(Model m,Step* a){
    int t=a->position,id=int(a->ids[t]);
    if(id>=V||id<0){bad(&a->mail.err,1);id=0;}
    for(int j=gid();j<H;j+=stride())a->state[j]=I(m.w[tile(id,j)])*(1<<28);
}
template<bool readout> G void matvec(const S* w,int count,Step* a,const Constants* c){
    int row=gid()>>5;
    if(row>=count)return;
    I sum=0;
    #pragma unroll
    for(int b=0;b<5;b++){
        int off=tile(row,b*K)+lane()*4;
        #pragma unroll
        for(int j=0;j<512;j+=128){
            short4 x=*reinterpret_cast<const short4*>(w+off+j);
            int i=b*K+lane()*4+j;
            double4 y=*reinterpret_cast<const double4*>(a->h+i);
            if constexpr(readout){
                sum+=I(x.x*c->gain[i])*I(y.x)+I(x.y*c->gain[i+1])*I(y.y)
                     +I(x.z*c->gain[i+2])*I(y.z)+I(x.w*c->gain[i+3])*I(y.w);
            }else{
                sum+=I(x.x*int(y.x))+x.y*int(y.y)+x.z*int(y.z)+x.w*int(y.w);
            }
        }
    }
    sum=warp(sum);
    if(!lane()){
        if constexpr(readout)a->logits[row]=sum;
        else a->proj[row]=sum;
    }
}
G void cache_qkv(Model m,Step* a,int l){
    int h=blockIdx.x,j=threadIdx.x,t=a->position;
    I power=1<<m.c->exp[l][h];
    I v=((a->proj[h*128+j]+32768)>>16)*power;
    if(h>=40){a->values[l][t][(h-40)*128+j]=int(v);return;}
    I mate=((a->proj[h*128+(j^64)]+32768)>>16)*power;
    I norm=all(v*v);
    __shared__ Head head;
    if(!j)head=denominator(norm,&a->mail);
    __syncthreads();
    I out=rd(mul_phase(m.c,l,h,t,j,v,mate),head.d);
    if(out < -32768||out>=32768)bad(&a->mail.err,15);
    if(h<32)a->rotated[h*128+j]=S(out);
    else a->keys[l][t][(h-32)*128+j]=S(out);
}
G void scores_step(Step* a,int l){
    int k=gid()/32%T,h=gid()/(32*T);
    if(k>a->position)return;
    int i=lane()*4;
    auto u=*reinterpret_cast<const short4*>(a->rotated+h*128+i);
    auto v=*reinterpret_cast<const short4*>(a->keys[l][k]+h/4*128+i);
    I s=I(u.x*v.x)+u.y*v.y+u.z*v.z+u.w*v.w;
    s=warp(s);
    if(!lane())a->attention[h][k]=s;
}
G void mass_step(Model m,Step* a){
    int t=a->position,h=blockIdx.x;
    I obs[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=threadIdx.x+j*256;
        obs[j]=k<=t?a->attention[h][k]:-(I(1)<<46);
    }
    Row row;
    shift_row(m.c,obs,t,row,&a->mail);
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=threadIdx.x+j*256;
        if(k<=t)a->attention[h][k]=mass(m.c,row.shift-obs[j])+(k==t?MASS-row.total:0);
    }
}
G void blend_step(Step* a,int l){
    int j=threadIdx.x,h=blockIdx.x;
    I z=0;
    for(int k=0;k<=a->position;k++)z+=a->attention[h][k]*a->values[l][k][h/4*128+j];
    a->product[h*128+j]=z;
}
G void transposed_step(const S* w,Step* a){
    int j=blockIdx.x*128+threadIdx.x;
    int first=blockIdx.y*128;
    I z=0;
    #pragma unroll 8
    for(int r=first;r<first+128;r++)z+=a->product[r]*w[tile(r,j)];
    a->parts[blockIdx.y*H+j]=z;
}
template<int groups,int scale> G void residual_step(Step* a){
    int j=gid();
    I z=0;
    for(int r=0;r<groups;r++)z+=a->parts[r*H+j];
    a->state[j]+=z*scale;
}
G void adjust_step(Model m,Step* a,int l){
    if(threadIdx.x)return;
    U first=size_t(MD+l*STRIP+UM)*TILE;
    for(auto e:m.c->edits)if(e.pos>=first&&e.pos<first+U(F)*H){
        int i=int(e.pos-first);
        int row=i/(5*TILE)*K+i/K%K,col=(i/TILE%5)*K+i%K;
        a->proj[F+row]+=I(e.delta)*I(a->h[col]);
    }
}
G void nonlinear_step(Model m,Step* a){
    int j=gid();
    a->product[j]=a->proj[F+j]*m.activation(int(a->proj[j]));
}
G void emit_step(Step* a){
    I key=INT64_MIN;
    for(int i=threadIdx.x;i<V;i+=blockDim.x)key=max(key,((a->logits[i]+UNIT/2)>>22)*PAD-i);
    key=maxblock(key);
    if(!threadIdx.x){
        U32 next=++a->position;
        if(next>=a->prompt)a->ids[next]=unsigned((-key%PAD+PAD)%PAD);
    }
}
inline void step(cudaStream_t s,Model m,Step* a){
    begin_token<<<10,256,0,s>>>(m,a);
    for(int l=0;l<L;l++){
        auto base=m.w+size_t(MD+STRIP*l)*TILE;
        direction<false><<<1,K,0,s>>>(2*l,{},a->state,a->h,&a->mail);
        matvec<false><<<6144/8,256,0,s>>>(base,6144,a,m.c);
        cache_qkv<<<48,128,0,s>>>(m,a,l);
        scores_step<<<T*4,256,0,s>>>(a,l);
        mass_step<<<32,256,0,s>>>(m,a);
        blend_step<<<32,128,0,s>>>(a,l);
        transposed_step<<<dim3(H/128,32),128,0,s>>>(base+OM*TILE,a);
        residual_step<32,64><<<10,256,0,s>>>(a);
        direction<false><<<1,K,0,s>>>(2*l+1,{},a->state,a->h,&a->mail);
        matvec<false><<<2*F/8,256,0,s>>>(base+GM*TILE,2*F,a,m.c);
        if(l>=34)adjust_step<<<1,1,0,s>>>(m,a,l);
        nonlinear_step<<<F/256,256,0,s>>>(m,a);
        transposed_step<<<dim3(H/128,76),128,0,s>>>(base+DM*TILE,a);
        residual_step<76,1><<<10,256,0,s>>>(a);
    }
    direction<false><<<1,K,0,s>>>(72,{},a->state,a->h,&a->mail);
    matvec<true><<<V/8,256,0,s>>>(m.w,V,a,m.c);
    emit_step<<<1,512,0,s>>>(a);
    GPU(cudaGetLastError());
}
} // namespace q4
