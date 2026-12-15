// I0251. Two copies in every internal level, one expansion of the leaves.
#include "../shift-opening/shift.cu"
constexpr int bins17=1<<17, plane20=1<<20, leaves=1<<26, count25=1<<25;
constexpr U stride27=2ULL*leaves;
struct LR {E a,b;};
DEV LR pairmul(LR x,LR y){return {x.a*y.a,x.b*y.b};}
DEV E powbase(E v,unsigned n){
    E a={1,0};
    while(n){if(n&1)a=a*v;n>>=1;if(n)v=v*v;}
    return a;
}
DEV E child(E z,int key){return key<0?E{1,0}:z-E{(U)key,0};}
DEV E lerp(E a,E b,E x){return a+x*(b-a);}

DEV int lowDigit(const I *a,int i,int pos,int shift,int lift,int mode,const I *c,const I *s){
    I y=a[i];
    if(mode==1){
        int k=pos*64+(i/2)%64;
        y=c[k]*y+((i&1)?s[k]:-s[k])*a[i^1];
    }else if(mode==2)y*=4096;
    // Low bits of a possibly negative signed integer use unsigned arithmetic.
    return int((U(y+(1LL<<(shift-1)))<<lift)&(bins17-1));
}
DEV LR getPair(int level,int step,int i,const E *buf,const int *keys,E z){
    int n=level+(level!=25);
    if(step){
        int offset=(step&1)?0:1<<n;
        return {buf[offset+i],buf[offset+(1<<(n-step))+i]};
    }
    if(level==25)return {child(z,keys[i]),child(z,keys[count25+i])};
    // Last input bit is the copy. Its two children are separated by 2^level.
    int c=1<<level,at=4*c+i+(i>=c?c:0);
    return {buf[at],buf[at+c]};
}
DEV Three terms(LR x,LR y,E w){
    return {w*(x.a*x.b),w*(y.a*y.b),w*((y.a-x.a)*(y.b-x.b))};
}
DEV LR folded(LR x,LR y,E r){
    return {lerp(x.a,y.a,r),lerp(x.b,y.b,r)};
}

#ifdef __CUDA__
GPU void collectWords(const I *a,int n,int ny,int shift,int lift,int mode,int start,const int *index,
                      const I *c,const I *s,const int *base,int *keys){
    int x=bx()*256+lane();
    if(x>=n*ny)return;
    int j=x/ny,i=x%ny,pos=j%1024,slot=start;
    if(index){
        int k=0;
        while(index[k+1]<=j)k++;
        slot+=k;
        pos=index[25+j];
    }else slot+=j/1024;
    keys[U(slot)*leaves+base[i>>10]+pos*1024+(i&1023)]=lowDigit(a+U(j)*ny,i,pos,shift,lift,mode,c,s);
}
GPU void histogram(const int *keys,unsigned *counts,const int *heights){
    int s=by_index();
    counts+=s*(bins17+1);
    keys+=U(s)*leaves;
    for(int i=bx()*256+lane();i<leaves;i+=width()*256){
        int key=keys[i];
        int role=2*((i>>20)&31)+(i>>25);
        bool valid=(i&1023)<heights[role];
        if(!valid && key==-1)continue;
        int t=valid && unsigned(key)<bins17?key:bins17;
        asm volatile("red.global.add.u32 [%0], %1;"::"l"(counts+t),"r"(1):"memory");
    }
}
GPU void countRoots(const unsigned *hist,const E *pole,const LR *partial,LR *out){
    SHARED LR work[256];
    int s=by_index(),i=lane();
    LR z={{1,0},{1,0}};
    if(hist){
        int j=bx()*256+i;
        unsigned n=hist[s*(bins17+1)+j];
        z={powbase(child(pole[2*s],j),n),powbase(child(pole[2*s+1],j),n)};
    }else z=pairmul(partial[512*s+i],partial[512*s+i+256]);
    work[i]=z;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=pairmul(work[i],work[i+d]);}
    if(!i)out[s*width()+bx()]=work[0];
}
// Layout P_m starts at 2^(m+1) within a slot and contains 2^m cells per copy.
GPU void products(const int *keys,const E *pole,int level,E *buf,LR *roots){
    int i=bx()*256+lane(),s=by_index(),size=1<<level;
    if(i>=size)return;
    buf+=U(s)*stride27;
    keys+=U(s)*leaves;
    E a,b;
    if(level==25){
        int x=keys[i],y=keys[count25+i];
        E v=pole[2*s],w=pole[2*s+1];
        a=child(v,x)*child(v,y);
        b=child(w,x)*child(w,y);
    }else{
        E *p0=buf+size*4+i;
        a=p0[0]*p0[size];
        b=p0[size*2]*p0[size*3];
    }
    buf[size*2+i]=a;
    buf[size*3+i]=b;
    if(!level)roots[s]={a,b};
}
// Evaluate the tail weights in two tables. Avoid division at Boolean points.
GPU void suffix(const E *point,int n,int step,int g,int h,E *weights){
    int s=by_index(),t=bx()*256+lane();
    int left=n-step-1,low=left>12?12:left;
    for(int block=0;block<2;block++){
        int off=step+1+(block?low:0),bits=block?left-low:low;
        if(t>=(1<<bits))continue;
        E a={1,0};
        for(int j=0;j<bits;j++){
            E q=point[s*n+off+j];
            bool one=t&(1<<j);
            E z=one?q:E{1,0}-q;
            if(off+j+1==n)z=scale(z,one?h:g);
            a=a*z;
        }
        weights[s*8192+block*4096+t]=a;
    }
}
GPU void proveRound(int level,int step,const E *buf,const int *keys,const E *z,
                    const E *weights,const Three *partial,int chunks,Three *out){
    SHARED Three work[256];
    int s=by_index(),i=lane(),bits=level+(level!=25)-step-1;
    Three sum={};
    if(partial){
        for(int j=i;j<chunks;j+=256)sum=plus(sum,partial[s*chunks+j]);
    }else{
        buf+=U(s)*stride27;
        keys+=U(s)*leaves;
        weights+=s*8192;
        E shift=z[s];
        for(int j=bx()*256+i;j<(1<<bits);j+=width()*256){
            LR x=getPair(level,step,2*j,buf,keys,shift);
            LR y=getPair(level,step,2*j+1,buf,keys,shift);
            sum=plus(sum,terms(x,y,weights[j&4095]*weights[4096+(j>>12)]));
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=plus(work[i],work[i+d]);}
    if(!i)out[s*width()+bx()]=work[0];
}
GPU void reduceRound(int level,int step,E *buf,const int *keys,const E *z,
                     const E *r,const E *lifts,LR *ends){
    int s=by_index(),n=level+(level!=25),j=bx()*256+lane(),size=1<<(n-step-1);
    if(j>=size)return;
    buf+=U(s)*stride27;
    keys+=U(s)*leaves;
    LR x=getPair(level,step,2*j,buf,keys,z[s]),y=getPair(level,step,2*j+1,buf,keys,z[s]);
    LR v=folded(x,y,r[s]);
    if(level==25 && step==19){
        v.a=v.a*lifts[2*j];
        v.b=v.b*lifts[2*j+1];
    }
    if(size==1){ends[s]=v;return;}
    int offset=(step&1)?1<<n:0;
    buf[offset+j]=v.a;
    buf[offset+j+size]=v.b;
}
// Separate verification pass in logical role order using original unsigned keys.
GPU void directWord(const int *keys,const E *z,const E *coeff,const E *partial,int chunks,E *out){
    SHARED E work[256];
    int s=by_index(),i=lane();
    E sum={};
    if(partial){
        for(int j=i;j<chunks;j+=256)sum=sum+partial[s*chunks+j];
    }else{
        keys+=U(s)*leaves;
        coeff+=s*(2048+64);
        for(int j=bx()*256+i;j<leaves;j+=width()*256){
            int r=j>>20,slot=(r>>1)+((r&1)<<5);
            E leaf=child(z[s],keys[(slot<<20)+(j&(plane20-1))]);
            sum=sum+(coeff[2048+r]*coeff[1024+((j>>10)&1023)])*(coeff[j&1023]*leaf);
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=work[i]+work[i+d];}
    if(!i)out[s*width()+bx()]=work[0];
}
#else
extern "C" void fixture(const I *a,int n,int shift,int lift,int mode,int position,
                        const I *c,const I *s,int *out){
    for(int i=0;i<n;i++)out[i]=lowDigit(a,i,position,shift,lift,mode,c,s);
}
extern "C" void fixtureRound(const E *p,const E *h,E *out){
    LR a={p[0],p[1]},b={p[2],p[3]};
    Three t=terms(a,b,h[0]);
    LR f=folded(a,b,h[1]);
    out[0]=t.zero;out[1]=t.one;out[2]=t.two;out[3]=f.a;out[4]=f.b;
    out[5]=powbase(p[0],65537);
}
#endif
