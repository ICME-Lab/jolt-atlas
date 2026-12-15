// I0234 and I0235. Layout and rounding follow FlashProve docs/model.md section 11.
// GGML format credits and license are in NOTICE.
#include "inner.cu"
using Byte=unsigned char;
struct Plane { U start,base,layout,gamma; };
DEV float half_value(const Byte *a){
    unsigned short h=unsigned(a[0])+(unsigned(a[1])<<8);
#ifdef __CUDA__
    float v;asm("cvt.f32.f16 %0,%1;":"=f"(v):"h"(h));return v;
#else
    return float(__builtin_bit_cast(_Float16,h));
#endif
}
DEV int nearest(float a){
#ifdef __CUDA__
    int v;asm("cvt.rni.s32.f32 %0,%1;":"=r"(v):"f"(a));return v;
#else
    return int(__builtin_nearbyintf(a));
#endif
}
DEV float gguf(const Byte *a,int bytes,int i){
    if(bytes==1024)return reinterpret_cast<const float*>(a)[i];
    int j=i>>5,k=i&31;
    if(bytes==210){
        int t=j&3,q=j>>2;
        int lo=(a[64*q+32*(t&1)+k]>>(4*(t>>1)))&15;
        int hi=(a[128+32*q+k]>>(2*t))&3;
        int sc=static_cast<signed char>(a[192+(i>>4)]);
        return (half_value(a+208)*float(sc))*float(lo+(hi<<4)-32);
    }
    int f=a[4+(j&3)],g=a[8+(j&3)],u=a[12+(j&3)];
    int scale=j<4?(f&63):((u&15)|((f>>6)<<4));
    int mn=j<4?(g&63):((u>>4)|((g>>6)<<4));
    int c=(a[(bytes-128)+32*(j>>1)+k]>>(4*(j&1)))&15;
    if(bytes==176)c|=((a[16+k]>>j)&1)<<4;
    return (half_value(a)*float(scale))*float(c)-half_value(a+2)*float(mn);
}
#ifdef __CUDA__
// Natural destination for range and digest checks or inference. During the PCS
// pass the physical address includes the padded tail of every slab.
template<int mode>
DEV void decode(const Byte *src,const Plane *planes,const float *gain,void *out,int e){
    unsigned slab=bx()>>12,row=(bx()>>2)&1023,q=bx()&3,t=lane();
    Plane s=planes[slab];
    unsigned h=s.layout&65535,b=(s.layout>>16)&65535;
    unsigned col=q*256+t;
    if(row>=h){
        if constexpr(mode==3)static_cast<short*>(out)[bx()*256+t]=0;
        return;
    }
    U dst=s.base+U(row)*(s.layout>>32)+col;
    const Byte *block=src+s.start+U(row*4+q)*b;
    float z=gguf(block,b,t)*gain[U32(s.gamma)+col];
    if constexpr(mode==0)static_cast<float*>(out)[dst]=z;
    else{
        if constexpr(mode==3)e=int(s.gamma>>32);
        int n=nearest(z*float(1ULL<<e));
        if constexpr(mode==1)static_cast<int*>(out)[dst]=n;
        if constexpr(mode==2)static_cast<short*>(out)[dst]=short(n);
        if constexpr(mode==3)static_cast<short*>(out)[bx()*256+t]=short(n);
    }
}
GPU void measure(const Byte *a,const Plane *s,const float *g,float *v){decode<0>(a,s,g,v,0);}
GPU void embedding(const Byte *a,const Plane *s,const float *g,int *v){decode<1>(a,s,g,v,10);}
GPU void matrix(const Byte *a,const Plane *s,const float *g,short *v,int e){decode<2>(a,s,g,v,e);}
GPU void physical(const Byte *a,const Plane *s,const float *g,short *v){decode<3>(a,s,g,v,0);}

// One thread per input or output coordinate. Output projection reads the
// interpreter's unshifted products. Inputs occupy the separate V vectors.
GPU void capture(const I *x,const I *y,int nx,int ny,int stride,int slot0,int head,
                 const int *route,const E *time_w,const E *row_w,const E *tags,
                 const int *base,int routed,E *v,E *claims){
    int t=bx()*256+lane(),s=by_index(),slot=slot0+s;
    if(t>=nx+ny)return;
    int first=route?route[s]:s*(head?1:1024);
    int stop=route?route[s+1]:(s+1)*(head?1:1024);
    if(stop==first)return;
    bool input=t<nx;
    int k=input?t:t-nx;
    const I *a=input?x:y;
    int pitch=input?stride:ny;
    E sum={0,0};
    for(int j=first;j<stop;j++){
        int pos=head?1024:route?route[25+j]:(j&1023);
        E z=time_w[pos];
        U n=signed64(a[j*pitch+k]);
        sum=sum+E{mul(z.x,n),mul(z.y,n)};
    }
    if(input){
        int off=slot*C*N;
        if(routed>=0)v[off+permute(routed+k)]=sum*tags[(ny+1023)>>10];
        else for(int j=0;j<((ny+1023)>>10);j++)v[off+permute(base[j]+k)]=sum*tags[j];
    }else{
        int index=slot*202048+k;
        claims[index]=claims[index]+sum*row_w[k&1023]*tags[k>>10];
    }
}
// With lo,hi contract the original vectors at the final point. With no
// weights, reduce the fixed-width output accumulators or the temporary sums.
GPU void collapse(const E *a,int n,const E *lo,const E *hi,E *out){
    SHARED E y[256];
    int t=lane(),s=by_index();
    E z={0,0};
    for(int j=bx()*256+t;j<n;j+=width()*256){
        E x=a[s*n+j];
        if(lo)x=x*lo[j&1023]*hi[j>>10];
        z=z+x;
    }
    y[t]=z;
    for(int d=128;d;d>>=1){sync();if(t<d)y[t]=y[t]+y[t+d];}
    if(t==0)out[s*width()+bx()]=y[0];
}
#else
extern "C" void host_quant(const Byte *a,int bytes,const float *g,float *v,int *w,int n,int e){
    for(int i=0;i<n;i++){
        // Each 256-element block begins at its own byte boundary.
        float z=gguf(a+U(i/256)*bytes,bytes,i%256)*g[i%1024];
        v[i]=z;w[i]=nearest(z*float(1ULL<<e));
    }
}
#endif
