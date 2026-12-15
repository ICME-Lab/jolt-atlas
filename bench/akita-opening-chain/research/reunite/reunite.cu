// I0252. Time-dependent coefficients, local rows and shared model reads.
#include "../low-products/low.cu"
constexpr int Bx=49, s22=22*1024, plane=1<<20;
constexpr int span=50*plane, shortX=4*5120*1024, wideX=16384*1024;
struct Shape {int c,h,k,e,m;};
DEV int atZ(int c,int t,int i){return (c*1024+t)*1024+i;}
DEV I signedY(const I *x,int i,int t,int m,const I *co,const I *si){
    if(!m)return x[i];
    if(m==2)return 4096*x[i];
    int a=t*64+((i>>1)&63);
    return co[a]*x[i]+((i&1)?si[a]:-si[a])*x[i^1];
}
DEV E corrected(E z,E inv,I y,int k,int e,bool live){
    if(!live)return inv;
    I half=1LL<<(k-1),g=(y+half)>>(17-e);
    return (z+scale(E{1,0},g*(1LL<<17)))*inv-E{(U)half,0};
}
DEV E rot(E a,E b,I c,I s,int i){
    return scale(a,c)+scale(b,(i&1)?-s:s);
}

#ifndef __CUDA__
#define GPU extern "C"
#define SHARED static
static unsigned jt,js;
extern "C" void choose(unsigned t,unsigned s){jt=t;js=s;}
DEV unsigned lane(){return jt&255;}
DEV unsigned bx(){return jt>>8;}
DEV unsigned by_index(){return js;}
DEV unsigned width(){return 1;}
DEV void sync(){}
#endif
// Compact x is one of a,o,m,xr. The down inputs retain all signed 64 bits.
GPU void packZ(const I *x,const I *z,int n,int nx,int ny,int pitch,int start,const int *index,
               int use,int role,short *compact,I *wide,I *raw){
    int k=bx()*256+lane(),length=nx>ny?nx:ny;
    if(k>=n*length)return;
    int j=k/length,i=k%length,t=j%1024,s=start;
    if(index){
        int h=0;
        while(index[h+1]<=j)h++;
        s+=h;t=index[25+j];
    }else s+=j/1024;
    if(i<ny && role>=0)raw[U(s)*span+atZ(role+i/1024,t,i&1023)]=z[j*ny+i];
    if(i>=nx || use<0)return;
    I a=x[U(j)*pitch+i];
    if(use<4)compact[U(s)*shortX+(use*1024+t)*5120+i]=short(a);
    else wide[U(s)*wideX+t*16384+(use-4)*8192+i]=a;
}
GPU void makeKeys(const I *raw,const Shape *shape,const I *co,const I *si,int *keys){
    int s=by_index(),x=bx()*256+lane();
    Shape q=shape[2*((x>>20)&31)+(x>>25)];
    int i=x&1023,t=(x>>10)&1023;
    keys[U(s)*leaves+x]=i<q.h?lowDigit(raw+U(s)*span+atZ(q.c,t,0),i,t,q.k,q.e,q.m,co,si):-1;
}
// Form the high correction directly from the unshifted values, without using the keys.
GPU void correctZ(const I *raw,const Shape *shape,const I *co,const I *si,const E *inv,const E *w,
                  const E *partial,int count,E *out){
    SHARED E work[256];
    E sum={};
    int s=by_index(),i=lane();
    if(partial){
        for(int j=i;j<count;j+=256)sum=sum+partial[s*count+j];
    }else{
        w+=s*2113;
        for(int j=bx()*256+i;j<leaves;j+=width()*256){
            int r=j>>20,t=(j>>10)&1023,k=j&1023;
            Shape q=shape[r];
            I y=k<q.h?signedY(raw+U(s)*span+atZ(q.c,t,0),k,t,q.m,co,si):0;
            E v=corrected(w[2112],inv[r],y,q.k,q.e,k<q.h);
            sum=sum+(w[2048+r]*w[1024+t])*(w[k]*v);
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=work[i]+work[i+d];}
    if(!i)out[s*width()+bx()]=work[0];
}
// Public ordinary and rotated coefficients alternate with raw output planes.
GPU void localZ(const I *raw,const I *co,const I *si,const E *w,const E *tag,int rp,E *out){
    int s=by_index(),j=bx()*256+lane(),t=j>>7,i=j&127;
    raw+=U(s)*span;
    tag+=s*400;
    w+=s*1152;
    out+=s*4*size17+j;
    E normal={},rotary={};
    for(int c=0;c<50;c++){
        E z={};
        for(int h=0;h<(c==49?1:8);h++){
            I a=raw[atZ(c,t,h*128+i)];
            z=z+scale(tag[8*c+h],a);
        }
        if(c<6)rotary=rotary+z;
        else normal=normal+z;
    }
    int k=t*64+(i>>1);
    out[0]=w[128+t]*w[i];
    out[size17]=rp?normal:normal+scale(rotary,4096);
    out[2*size17]=rp?w[128+t]*rot(w[i],w[i^1],co[k],si[k],i):E{};
    out[3*size17]=rp?rotary:E{};
}
GPU void busMsg(const E *a,int groups,int n,const Three *part,int count,Three *out){
    SHARED Three work[256];
    int s=by_index(),i=lane();
    Three sum={};
    if(part){
        for(int j=i;j<count;j+=256)sum=plus(sum,part[s*count+j]);
    }else{
        a+=s*2*groups*n;
        for(int j=bx()*256+i;j<groups*(n/2);j+=width()*256){
            int z=(j/(n/2))*2*n+(2*j%n);
            sum=plus(sum,bilinear(a+z,a+z+n));
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=plus(work[i],work[i+d]);}
    if(!i)out[s*width()+bx()]=work[0];
}
GPU void busFold(const E *a,int length,const E *r,E *out){
    int s=by_index(),j=bx()*256+lane();
    if(j>=length)return;
    int k=s*length+j;
    out[k]=lerp(a[2*k],a[2*k+1],r[s]);
}
// At this point the two time vectors are allowed to differ between all slots.
DEV E timeAt(const E *w,int t,int coeff){
    return coeff==1?w[2048+t]:coeff==2?scale(w[t],4096):w[t];
}
GPU void rowZ(const I *raw,const E *time,int mode,E *out){
    int s=by_index(),j=bx()*256+lane(),c=j>>10,i=j&1023;
    if(c==49 && i>=128){out[s*51200+j]=E{};return;}
    time+=s*4096;
    raw+=U(s)*span+atZ(c,0,i);
    E sum={};
    for(int t=0;t<1024;t++)sum=sum+scale(timeAt(time,t,c<6?mode:0),raw[1024*t]);
    out[s*51200+j]=sum;
}
GPU void retainZ(const E *rows,const E *tags,int routed,E *out){
    int s=by_index(),i=bx()*256+lane();
    rows+=s*51200+i;
    tags+=s*50;
    out+=s*s22+i;
    E z={};
    for(int c=0;c<50;c++){
        bool gr=routed && ((20<=c && c<28) || (36<=c && c<44));
        E x=rows[1024*c];
        if(gr)out[(1+(c>=36?8+c-36:c-20))*1024]=x;
        else if(44<=c && c<49)out[(17+c-44)*1024]=x;
        else z=z+tags[c]*x;
    }
    out[0]=z;
}
// mode 0 ordinary, 1 rotated, 2 plain Q/K, 3 masked gate or up, 4 masked down.
GPU void inputZ(const short *compact,const I *wide,const E *times,int mode,int group,
                const int *index,int layer,int k,int pieces,const int *base,const E *tags,E *v){
    int s=by_index(),i=bx()*256+lane(),e=0,lo=0,hi=1024;
    compact+=U(s)*shortX;wide+=U(s)*wideX;
    times+=s*4096;
    v+=U(s)*C*N;
    if(mode>=3){
        e=i/k;i=i%k;
        index+=s*1153;
        lo=index[e];hi=index[e+1];
        if(lo==hi)return;
    }
    E sum={};
    for(int j=lo;j<hi;j++){
        int t=mode>=3?index[129+j]:j;
        I a=group<4?I(compact[(group*1024+t)*5120+i]):wide[t*16384+(group-4)*8192+i];
        sum=sum+scale(timeAt(times,t,mode),a);
    }
    if(mode>=3){
        int dest=(mode==3?0:15*N)+((layer/2)*128+e)*k;
        v[permute(dest+i)]=sum;
    }else for(int j=0;j<pieces;j++){
        if(base[j]>=0)v[permute(base[j]+i)]=group==4?sum:tags[50*s+j]*sum;
    }
}
GPU void headZ(const I *x,const I *z,const int *base,const E *tags,E *v,E *out){
    int s=by_index(),i=bx()*256+lane();
    tags+=s*198;
    if(i<1024){
        E sum={};
        for(int j=0;1024*j+i<202048;j++)sum=sum+scale(tags[j],z[s*202048+1024*j+i]);
        out[s*s22+i]=sum;
    }
    I a=x[s*5120+i];
    for(int j=0;j<198;j++)v[s*C*N+permute(base[j]+i)]=scale(tags[j],a);
}
// Each block has three separable coefficient/output pairs with a common point.
GPU void expandZ(const E *hold,const E *weights,E *a){
    int s=by_index(),z=bx()*256+lane(),b=z>>14,i=z&1023,j=(z>>10)&15;
    hold+=(b*24+s)*s22+i;
    weights+=(s*Bx+b)*1045;
    a+=(s*Bx+b)*6*16384+(z&16383);
    E w=weights[i];
    a[0]=j?E{}:w;
    a[16384]=hold[0];
    a[2*16384]=w*weights[1024+j];
    a[3*16384]=hold[(1+j)*1024];
    a[4*16384]=j<5?w*weights[1040+j]:E{};
    a[5*16384]=j<5?hold[(17+j)*1024]:E{};
}
GPU void weightZ(E *v,const int *which,const E *scale){
    int s=by_index(),i=bx()*256+lane();
    int t=which[i>>10],z=s*C*N+permute(i);
    if(t<0)v[z]=E{};
    else v[z]=v[z]*scale[s*Bx*8+t];
}
#ifndef __CUDA__
extern "C" void hostCorrection(const I *x,int n,int k,int e,int mode,int t,const I *co,const I *si,
                           const E *z,const E *inv,E *out){
    for(int i=0;i<n;i++){
        I y=signedY(x,i,t,mode,co,si);
        out[i]=corrected(z[0],inv[0],y,k,e,true);
    }
    out[n]=corrected(z[0],inv[0],0,0,e,false);
}
#endif
