// I0253. Contract a resident matrix in both directions using exact field arithmetic.
#include "../reunite/reunite.cu"

DEV int relative(int e,int k,int ne){return (((k>>10)*ne+e)<<10)+(k&1023);}
DEV E innerRow(const short *w,int k,int h,const E *r){
    E a={};
    for(int j=0;j<h;j++)a=a+scale(r[j],I(w[j*k]));
    return a;
}
DEV E innerSlice(const short *w,int k,int ne,int e,int i,const E *v){
    E a={};
    for(int c=i;c<k;c+=256)a=a+scale(v[c&1023]*v[1024+(c>>10)*ne+e],I(w[c]));
    return a;
}
GPU void projectA(const short *w,int ne,int ny,int k,const E *r,E *out){
    int i=bx()*256+lane(),piece=by_index(),e=i/k,j=i%k;
    int top=piece*1024,h=ny-top;
    if(h>1024)h=1024;
    out[piece*ne*k+relative(e,j,ne)]=innerRow(w+(U(e)*ny+top)*k+j,k,h,r);
}
GPU void mixA(const E *w,const E *amp,int n,int pieces,int start,int stride,int length,E *a){
    int s=by_index(),i=bx()*256+lane();
    E v={};
    for(int j=0;j<pieces;j++)v=v+w[j*n+i]*amp[s*stride+start+j];
    a[s*length+i]=a[s*length+i]+v;
}
GPU void localA(const short *compact,const I *wide,const E *times,int mode,int group,
                const int *index,int k,int length,E *out){
    int s=by_index(),i=bx()*256+lane(),e=0,lo=0,hi=1024;
    compact+=U(s)*shortX;wide+=U(s)*wideX;
    times+=s*4096;
    if(mode>=3){
        e=i/k;i=i%k;
        index+=s*1153;
        lo=index[e];hi=index[e+1];
    }
    E sum={};
    for(int j=lo;j<hi;j++){
        int t=mode>=3?index[129+j]:j;
        I a=group<4?I(compact[(group*1024+t)*5120+i]):wide[t*16384+(group-4)*8192+i];
        sum=sum+scale(timeAt(times,t,mode),a);
    }
    out[s*length+relative(e,i,mode>=3?128:1)]=sum;
}
GPU void rawHeadA(const I *x,int length,E *out){
    int s=by_index(),i=bx()*256+lane();
    out[s*length+i]=E{signed64(x[s*5120+i]),0};
}
GPU void initHeadA(const I *z,const E *tag,E *out){
    int s=by_index(),i=bx()*256+lane();
    E sum={};
    for(int j=0;1024*j+i<202048;j++)sum=sum+scale(tag[s*198+j],z[s*202048+1024*j+i]);
    out[s*s22+i]=sum;
}
GPU void expandA(const E *hold,const E *weights,int blocks,E *a){
    int s=by_index(),z=bx()*256+lane(),b=z>>14,i=z&1023,j=(z>>10)&15;
    hold+=(b*24+s)*s22+i;
    weights+=(s*blocks+b)*1045;
    a+=(s*blocks+b)*6*16384+(z&16383);
    E w=weights[i];
    a[0]=j?E{}:w;
    a[16384]=hold[0];
    a[2*16384]=w*weights[1024+j];
    a[3*16384]=hold[(1+j)*1024];
    a[4*16384]=j<5?w*weights[1040+j]:E{};
    a[5*16384]=j<5?hold[(17+j)*1024]:E{};
}
GPU void projectB(const short *w,int ny,int k,int ne,const E *v,E *partial){
    SHARED E tree[256];
    int i=lane(),e=by_index(),j=bx();
    tree[i]=innerSlice(w+(U(e)*ny+j)*k,k,ne,e,i,v);
    for(int d=128;d;d>>=1){sync();if(i<d)tree[i]=tree[i]+tree[i+d];}
    if(!i)partial[e*ny+j]=tree[0];
}
GPU void finishB(const E *temp,int ne,int ny,E *w){
    int j=bx()*256+lane();
    E z={};
    if(j<ny)for(int e=0;e<ne;e++)z=z+temp[e*ny+j];
    w[j]=z;
}
GPU void retainB(const E *w,const E *coeff,const int *group,int pieces,E *held){
    int i=bx()*256+lane(),s=by_index();
    held+=s*s22+i;
    E normal={};
    for(int j=0;j<pieces;j++){
        int slot=group[j];
        E x=w[1024*j+i]*coeff[s*pieces+j];
        if(slot)held[slot*1024]=held[slot*1024]+x;
        else normal=normal+x;
    }
    held[0]=normal;
}
GPU void restoreB(const int *map,const E *rel,const E *coeff,int pieces,E *v){
    int s=by_index(),i=bx()*256+lane(),t=(i>>10)*3;
    int l=map[t],y=map[t+1],a=map[t+2];
    E z={};
    if(l>=0)z=(rel[2048*l+(i&1023)]*rel[2048*l+1024+y])*coeff[s*pieces+a];
    v[U(s)*C*N+permute(i)]=z;
}
#ifndef __CUDA__
extern "C" void cpuSlice(const short *w,int k,int ne,int e,const E *v,E *out){
    E a={};
    for(int i=0;i<256;i++)a=a+innerSlice(w,k,ne,e,i,v);
    out[0]=a;
}
#endif
