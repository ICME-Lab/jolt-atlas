// I0256. 32 digit roots per comparison point, bit first, copy second.
constexpr int strideC=1<<23;
GPU void storeC(const unsigned *counts,short *w){
    int s=by_index(),i=bx()*256+lane();
    unsigned c=counts[s*(bins17+1)+i];
    w+=U(s*tn+129)*N+i;
    for(int j=0;j<32;j++)w[j*bins17]=(c>>j)&1;
}
DEV E leafC(const short *w,const E *z,int k){
    int i=k>>6,j=k&31,t=(k>>5)&1;
    return w[j*bins17+i]?child(z[t],i):tOne;
}
DEV LR pairC(int level,int step,int i,const E *buf,const short *w,const E *z){
    int off=1<<level;
    if(step){
        int p=(step&1)?0:off;
        return {buf[p+i],buf[p+i+(off>>step)]};
    }
    if(level==22)return {leafC(w,z,i),leafC(w,z,i+off)};
    return {buf[2*off+i],buf[3*off+i]};
}
GPU void buildC(int n,const short *w,const E *z,E *buf,E *out){
    int s=by_index(),i=bx()*256+lane(),size=1<<n;
    if(i>=size)return;
    buf+=U(s)*strideC;
    LR x=pairC(n,0,i,buf,w+U(s*tn+129)*N,z+2*s);
    E a=x.a*x.b;
    buf[size+i]=a;
    if(n==6)out[64*s+i]=a;
}
GPU void roundC(int n,int step,const E *buf,const short *w,const E *z,
                const E *weights,const Three *partial,int chunks,Three *out){
    SHARED Three work[256];
    int s=by_index(),i=lane(),size=1<<(n-step-1);
    Three sum={};
    if(partial){
        for(int j=i;j<chunks;j+=256)sum=plus(sum,partial[s*chunks+j]);
    }else{
        buf+=U(s)*strideC;w+=U(s*tn+129)*N;z+=2*s;
        weights+=s*8192;
        for(int j=bx()*256+i;j<size;j+=width()*256){
            LR x=pairC(n,step,2*j,buf,w,z);
            LR y=pairC(n,step,2*j+1,buf,w,z);
            sum=plus(sum,terms(x,y,weights[j&4095]*weights[4096+(j>>12)]));
        }
    }
    work[i]=sum;
    for(int d=128;d;d>>=1){sync();if(i<d)work[i]=plus(work[i],work[i+d]);}
    if(!i)out[s*width()+bx()]=work[0];
}
GPU void foldC(int n,int step,E *buf,const short *w,const E *z,const E *r,LR *out){
    int s=by_index(),i=bx()*256+lane(),size=1<<(n-step-1);
    if(i>=size)return;
    buf+=U(s)*strideC;w+=U(s*tn+129)*N;z+=2*s;
    LR x=pairC(n,step,2*i,buf,w,z),y=pairC(n,step,2*i+1,buf,w,z);
    LR v=folded(x,y,r[s]);
    if(size==1){out[s]=v;return;}
    int off=(step&1)?1<<n:0;
    buf[off+i]=v.a;buf[off+i+size]=v.b;
}
