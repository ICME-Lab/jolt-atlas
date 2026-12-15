// I0254. Signed trace planes, live contraction and physical terminal.
#include "../early-inputs/early.cu"
constexpr int tm=194,tb=4,tp=4096,tn=129,total=tm*16,fields=37;
constexpr int controls=98,pubs=14;
constexpr E tOne={1,0};
DEV int hfirst(int j){
    return j<6?2*j:j==6?12:j<12?13+3*(j-7):j<28?28+2*(j-12):
        j<44?60+j-28:j<49?76+3*(j-44):122;
}
DEV int nd(int j){return j<6?2:j==6?1:j<12?3:j<28?2:j<44?1:j<49?3:2;}
DEV I bias(int j){return j>=12&&j<28?128:0;}
DEV bool encodeT(I x,int j,short *w,int pitch){
    x+=bias(j);
    for(int a=1;a<nd(j);a++){
        w[0]=short((x&65535)-32768);
        x>>=16;w+=pitch;
    }
    w[0]=short(x);
    return I(short(x))==x;
}
DEV I decodeT(const short *w,int j,int pitch){
    I x=w[(nd(j)-1)*pitch];
    for(int a=nd(j)-2;a>=0;a--)x=x*65536+w[a*pitch]+32768;
    return x-bias(j);
}
DEV E wordT(I a){return {signed64(a),0};}
DEV E lineT(E a,E b,int k){
    if(k<2)return k?b:a;
    return a+scale(b-a,k);
}
DEV E selectT(E v,E r){return tOne-r+v*(r+r-tOne);}
DEV int sideT(int s,int j,int i){return (s*pubs+j)*1024+i;}
DEV int limbT(int s,int j,int offset){return (s*tn+j)*1024+offset;}
#ifdef __CUDA__
DEV void badT(int *flag){
    int tmp;
    asm volatile("atom.global.or.b32 %0, [%1], 1;":"=r"(tmp):"l"(flag):"memory");
}
// Prime limbs use 32 tiles of 128 positions instead of 256.
GPU void keyT(const U *key,const W *tw,W *out,U32 m){
    SHARED U32 s[D];
    int g=bx(),t=lane(),a=(g/tp)%3;
    for(int j=t;j<D;j+=256)s[j]=limb(key[(g/(tp*3)*tp+g%tp)*D+j],a,m);
    forward(s,tw,m);
    for(int j=t;j<D;j+=256){
        U32 v=trim(trim(s[j],2*m),m);
        out[g*D+j]={v,U32((U(v)<<32)/m)};
    }
}
GPU void tilesT(const U32 *x,const W *key,U32 *buf,U32 m){
    int i=bx()%4*256+lane(),tile=(bx()/4)%32,first=(bx()/128)*4;
    U32 v[4][6]={};
    #pragma unroll 2
    for(int j=0;j<128;j++){
        int a=(128*tile+j)*D+i;
        U32 z[4];
        #pragma unroll
        for(int b=0;b<4;b++)z[b]=x[(first+b)*tp*D+a];
        #pragma unroll
        for(int r=0;r<6;r++){
            W w=key[r*tp*D+a];
            #pragma unroll
            for(int b=0;b<4;b++)v[b][r]=trim(v[b][r]+times(z[b],w,m),2*m);
        }
    }
    #pragma unroll
    for(int b=0;b<4;b++){
        #pragma unroll
        for(int r=0;r<6;r++)buf[(((first+b)*6+r)*32+tile)*D+i]=v[b][r];
    }
}
GPU void imageT(const U32 *buf,const W *inv,U32 *out,U32 m,U32 z){
    SHARED U32 s[D];
    int t=lane(),g=bx();
    for(int i=t;i<D;i+=256){
        U32 v=0;
        for(int j=0;j<32;j++)v=trim(v+buf[(g*32+j)*D+i],2*m);
        s[i]=trim(v,m);
    }
    sync();
    #pragma unroll
    for(int j=4;j>=0;j--){level<true>(s,t,1<<(2*j),inv,m);sync();}
    for(int i=t;i<D;i+=256)out[g*D+i]=U(s[i])*z%m;
}
// Widen before the signed wrap. -(-32768) is outside int16.
GPU void responseT(const short4 *w,const unsigned char *challenge,int4 *z){
    SHARED int4 table[768];
    int i=lane(),pos=bx();
    int4 sum={};
    for(int b=0;b<tm*tb;b++){
        short4 v=w[(b*tp+pos)*256+i];
        table[256+i]=int4{v.x,v.y,v.z,v.w};
        table[i]=table[512+i]=int4{-v.x,-v.y,-v.z,-v.w};
        sync();
        #pragma unroll
        for(int k=0;k<31;k++){
            int c=challenge[b*31+k];
            int4 a=table[i+(c<128?256:512)-2*(c&127)];
            sum.x+=a.x;sum.y+=a.y;sum.z+=a.z;sum.w+=a.w;
        }
        sync();
    }
    z[pos*256+i]=sum;
}
GPU void sealT(const I *raw,const short *compact,const short *silu,const I *wide,const Shape *shape,
               const I *co,const I *si,const int *route,int routed,short *out,int *flag){
    int s=by_index(),p0=bx()*256+lane(),i=p0&1023,t=p0>>10;
    raw+=U(s)*span;
    out+=U(s)*tn*N+p0;
    // The spare router words are included in its extension. Mask the public row weights.
    for(int c=0;c<49+routed;c++){
        Shape a=shape[c];
        I y=i<a.h?signedY(raw+atZ(c,t,0),i,t,a.m,co,si):0;
        I g=(y+(1LL<<(a.k-1)))>>(17-a.e);
        if(!encodeT(g,c,out+hfirst(c)*N,N))badT(flag);
        if(c>=28 && c<44){
            int at=(s*1024+t)*16384+(c-28)*1024+i;
            I u=silu[at];
            if(u<-4095||u>4095||u*g!=wide[at])badT(flag);
            out[(106+c-28)*N]=short(u);
        }
    }
    for(int j=0;j<15+5*routed;j++){
        short x=compact[((s*4+j/5)*1024+t)*5120+(j%5)*1024+i];
        out[(j<15?91+j:124+j-15)*N]=x;
        if(x<-2047||x>2047)badT(flag);
    }
    if(routed&&i>=128&&i<135)out[122*N]=(route[s*1024+t]>>(i-128))&1;
}
// H,R,ordinary,rotary,routed and sixteen pairs of SiLU and up values.
GPU void factorsT(const short *src,const E *a,E *data,int routed){
    int s=by_index(),j=bx()*256+lane();
    src+=U(s)*tn*N+j;
    data+=U(s)*fields*N+j;
    a+=s*controls;
    E h={},plain={},rotary={},xr={};
    for(int c=0;c<49;c++){
        I x=decodeT(src+hfirst(c)*N,c,N);
        h=h+scale(a[c],x);
        if(c>=28 && c<44){
            data[(5+(c-28)*2)*N]=wordT(src[(106+c-28)*N]);
            data[(6+(c-28)*2)*N]=wordT(x);
        }
    }
    for(int c=0;c<15;c++)plain=plain+scale(a[50+c],src[(91+c)*N]);
    for(int c=0;c<5;c++){
        rotary=rotary+scale(a[65+c],src[(91+c)*N]);
        xr=xr+scale(a[70+c],src[(124+c)*N]);
    }
    data[0]=h;
    data[N]=routed?scale(a[49],decodeT(src+122*N,49,N)):E{};
    data[2*N]=plain;data[3*N]=rotary;data[4*N]=xr;
}
GPU void prepareT(const short *src,const E *a,const E *rows,const E *features,
                  const E *end,int routed,E *tab){
    int s=by_index(),i=bx()*256+lane();
    tab+=s*pubs*1024+i;
    a+=s*controls;end+=s*4096;
    tab[0]=rows[s*2048+i];
    tab[1024]=i<128?tab[0]:E{};
    tab[2048]=features[i];
    tab[3072]=rows[s*2048+1024+i];
    tab[4096]=end[i];
    tab[5120]=end[2048+i];
    E w=tOne;
    for(int b=0;b<7;b++){
        E v=wordT(src[U(s*tn+122)*N+i*1024+128+b]);
        tab[1024*(6+b)]=v;
        w=w*selectT(v,a[91+b]);
    }
    tab[13*1024]=routed?w:E{};
}
GPU void pubT(const E *x,const E *r,int time,int n,E *y){
    int i=bx()*256+lane(),s=by_index();
    for(int j=0;j<13;j++){
        int off=sideT(s,j,0);
        if((j>=3)==bool(time)){
            if(i<n/2)y[off+i]=lerp(x[off+2*i],x[off+2*i+1],r[s]);
        }else y[off+i]=x[off+i];
    }
    if(!time)y[sideT(s,13,i)]=x[sideT(s,13,i)];
}
DEV E sampleT(const E *v,int time,int j,int i,int t,int k){
    int a=(j>=3?t:i);
    return ((j>=3)==bool(time))?lineT(v[1024*j+2*a],v[1024*j+2*a+1],k):v[1024*j+a];
}
DEV E pairT(const E *v,int j,int n,int k){
    return lineT(v[j*n],v[j*n+1],k);
}
GPU void mixT(const E *data,const E *v,const E *a,int size,int time,int routed,
              const E *prev,int count,E *out){
    SHARED E scratch[256];
    int s=by_index()/(time?11:4),k=by_index()%(time?11:4),id=lane();
    E sum={};
    if(prev){
        for(int j=id;j<count;j+=256)sum=sum+prev[by_index()*count+j];
    }else{
        int n=time?size:1024*size;
        v+=s*pubs*1024;data+=s*fields*n;a+=s*controls;
        for(int j=bx()*256+id;j<n/2;j+=width()*256){
            int i=time?0:j%(size/2),t=time?j:j/(size/2);
            const E *x=data+j*2;
            E h=sampleT(v,time,0,i,t,k)*pairT(x,0,n,k)+sampleT(v,time,1,i,t,k)*pairT(x,1,n,k);
            E direct=pairT(x,2,n,k),selected=pairT(x,4,n,k);
            for(int u=0;u<16;u++){
                E term=a[75+u]*(pairT(x,5+2*u,n,k)*pairT(x,6+2*u,n,k));
                if(routed && u>=8)selected=selected+term;
                else direct=direct+term;
            }
            E sel=v[13*1024+t];
            if(time&&routed){
                sel=tOne;
                for(int b=0;b<7;b++)sel=sel*selectT(sampleT(v,time,6+b,i,t,k),a[91+b]);
            }
            if(!routed)sel=E{};
            E z=sampleT(v,time,4,i,t,k)*(direct+sel*selected)+sampleT(v,time,5,i,t,k)*pairT(x,3,n,k);
            sum=sum+(h*sampleT(v,time,3,i,t,k)+sampleT(v,time,2,i,t,k)*z);
        }
    }
    scratch[id]=sum;
    for(int h=128;h>0;h/=2){sync();if(id<h)scratch[id]=scratch[id]+scratch[id+h];}
    if(!id)out[by_index()*width()+bx()]=scratch[0];
}
GPU void contractT(const short *v,const E *t,E *out){
    int j=bx()*256+lane(),i=j&1023;
    v+=U(j>>10)*N+i;
    E a={};
    for(int k=0;k<1024;k++)a=a+scale(t[k],v[k*1024]);
    out[j]=a;
}
GPU void evalT(const E *v,const E *f,E *out){
    SHARED E a[256];
    int h=bx(),s=by_index(),i=lane();
    v+=s*tn*1024;
    E x={};
    if(h<tn){for(int b=i;b<1024;b+=256)x=x+v[h*1024+b]*f[b];}
    else if(!i)x=v[122*1024+128+h-tn];
    a[i]=x;
    for(int j=128;j;j/=2){sync();if(i<j)a[i]=a[i]+a[i+j];}
    if(!i)out[s*136+h]=a[0];
}
GPU void stackT(const E *v,const E *f,const E *lambda,E *out){
    int s=by_index(),j=bx()*256+lane(),i=j&1023;
    int at=(j>>10)-s*tn;
    E w=(at>=0&&at<tn)?lambda[at]*f[i]:E{};
    if(at==122&&i>=128&&i<135)w=w+lambda[tn+i-128];
    out+=s*2*total*1024+(j>>14)*32768+(j&16383);
    out[0]=w;out[16384]=v[j];
}
GPU void partsT(const E *v,const E *a,E *out){
    int j=bx()*256+lane();
    v+=((j>>7)*4096)+8*(j&127);
    E z={};
    for(int b=0;b<4;b++)for(int i=0;i<8;i++)z=z+v[1024*b+i]*a[8*b+i];
    out[j]=z;
}
#endif

#ifndef __CUDA__
extern "C" bool digitsT(const I *x,short *v,int routed){
    for(int i=0;i<49+routed;i++){
        short *b=v+hfirst(i);
        if(!encodeT(x[i],i,b,1)||decodeT(b,i,1)!=x[i])return false;
    }
    return true;
}
#endif
