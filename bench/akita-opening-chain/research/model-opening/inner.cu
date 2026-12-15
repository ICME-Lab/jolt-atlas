// I0233. The exposed data ordering is [prime,m,block,row,limb,coefficient].
#include "dense.cu"
using U32=unsigned;
struct alignas(8) W {U32 v,k;};
DEV U32 trim(U32 x,U32 p0){return x>=p0?x-p0:x;}
DEV U32 times(U32 x,W y,U32 p0){
    return x*y.v-U32((U(x)*y.k)>>32)*p0;
}
DEV void pairF(U32 &x,U32 &y,W w,U32 m){
    U32 a=trim(x,2*m),b=times(y,w,m);
    x=a+b;y=a+2*m-b;
}
DEV void pairI(U32 &x,U32 &y,W w,U32 m){
    U32 a=x,b=y;
    x=trim(a+b,m);y=trim(times(a+m-b,w,m),m);
}
template<bool undo>
DEV void level(U32 *s,int t,int nodes,const W *tw,U32 m){
    int stride=256/nodes,j=t/stride,node=nodes+j;
    int a=j*stride*4+t%stride,b=a+stride,c=b+stride,d=c+stride;
    U32 x=s[a],y=s[b],z=s[c],w=s[d];
    if constexpr(undo){
        pairI(x,y,tw[2*node],m);pairI(z,w,tw[2*node+1],m);
        pairI(x,z,tw[node],m);pairI(y,w,tw[node],m);
    }else{
        pairF(x,z,tw[node],m);pairF(y,w,tw[node],m);
        pairF(x,y,tw[2*node],m);pairF(z,w,tw[2*node+1],m);
    }
    s[a]=x;s[b]=y;s[c]=z;s[d]=w;
}
DEV U32 limb(U x,int l,U32 m){
    U v=(x>>22)+((x>>21)&1);
    if (l==0) return m+U32((x+(1u<<21))&0x3fffff)-(1u<<21);
    return l==1 ? (v&0x1fffff) : (v>>21);
}
#ifdef __CUDA__
DEV void forward(U32 *s,const W *tw,U32 m){
    sync();
    #pragma unroll
    for(int j=0;j<5;j++){ level<false>(s,lane(),1<<(2*j),tw,m);sync(); }
}
GPU void key_transform(const U *matrix,const W *tw,W *key,U32 m){
    SHARED U32 s[D];
    int g=bx(),t=lane(),r=g/(P*3),l=(g/P)%3;
    #pragma unroll
    for(int u=0;u<4;u++){int i=t+256*u;s[i]=limb(matrix[(r*P+g%P)*D+i],l,m);}
    forward(s,tw,m);
    #pragma unroll
    for(int u=0;u<4;u++){
        int i=t+256*u;
        U32 x=trim(trim(s[i],2*m),m);
        key[g*D+i]={x,U32((U(x)<<32)/m)};
    }
}
GPU void weight_transform(const short *src,const W *tw,U32 *x,U32 m){
    SHARED U32 s[D];
    int g=bx(),t=lane();
    #pragma unroll
    for(int u=0;u<4;u++){int i=t+256*u;s[i]=m+src[g*D+i];}
    forward(s,tw,m);
    #pragma unroll
    for(int u=0;u<4;u++){int i=t+256*u;x[g*D+i]=s[i];}
}
// One lane reuses each public limb on four blocks and each weight on six images.
GPU void dot_tiles(const U32 *x,const W *key,U32 *buf,U32 m){
    int i=bx()%4*256+lane(),tile=(bx()/4)%256,first=bx()/1024*4;
    U32 v[4][6]={};
    #pragma unroll 2
    for(int j=0;j<128;j++){
        int a=(128*tile+j)*D+i;
        U32 z[4];
        #pragma unroll
        for(int b=0;b<4;b++)z[b]=x[(first+b)*P*D+a];
        #pragma unroll
        for(int r=0;r<6;r++){
            W w=key[r*P*D+a];
            #pragma unroll
            for(int b=0;b<4;b++)v[b][r]=trim(v[b][r]+times(z[b],w,m),2*m);
        }
    }
    #pragma unroll
    for(int b=0;b<4;b++){
        #pragma unroll
        for(int r=0;r<6;r++)buf[(((first+b)*6+r)*256+tile)*D+i]=v[b][r];
    }
}
GPU void finish_image(const U32 *buf,const W *inv,U32 *out,U32 m,U32 scale){
    SHARED U32 s[D];
    int t=lane(),g=bx();
    U32 v[4]={};
    #pragma unroll 8
    for(int j=0;j<256;j++){
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=trim(v[i]+buf[(g*256+j)*D+i*256+t],2*m);
    }
    #pragma unroll
    for(int i=0;i<4;i++)s[t+256*i]=trim(v[i],m);
    sync();
    #pragma unroll
    for(int j=4;j>=0;j--){level<true>(s,t,1<<(2*j),inv,m);sync();}
    #pragma unroll
    for(int u=0;u<4;u++){int i=t+256*u;out[g*D+i]=U(s[i])*scale%m;}
}
#endif
