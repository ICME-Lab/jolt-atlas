// I0259 and I0260. All incoming states are stored, the outgoing state is derived.
constexpr int vocabW=202048;
DEV I inputW(const short *w,int k){
    return decodeT(w+(143+3*k)*N,7,N);
}
DEV I changeW(const short *w,int k){
    return decodeT(w+(13+3*k)*N,7,N)+decodeT(w+(76+3*k)*N,44,N);
}
DEV U offsetW(int v,int g){
    return U((v>>14)*10+2*g)*(1<<24)+(v&16383)*1024;
}
#ifdef __CUDA__
GPU void stateW(short *w,const I *x,const I *y,int *flag){
    int s=by_index(),j=bx()*256+lane(),at=(s*1024+(j>>10))*5120+(j&1023);
    w+=U(s)*tn*N+j;
    for(int k=0;k<5;k++){
        I a=x[at+k*1024];
        if(!encodeT(a,7,w+(143+3*k)*N,N) || inputW(w,k)+changeW(w,k)!=y[at+k*1024])badT(flag);
    }
}
GPU void embedW(const int *raw,short *w){
    int v=bx()/4,i=(bx()&3)*256+lane();
    for(int g=0;g<5;g++){
        I x=v<vocabW?raw[v*5120+g*1024+i]:0;
        short *z=w+offsetW(v,g)+i;
        z[0]=short((x&65535)-32768);
        z[1<<24]=short(x>>16);
    }
}
DEV void sumW(E x,E *scratch,E *out){
    int i=lane();
    scratch[i]=x;
    for(int j=128;j;j/=2){sync();if(i<j)scratch[i]=scratch[i]+scratch[i+j];}
    if(!i)*out=scratch[0];
}
GPU void projectW(const short *w,const E *f,E *out){
    SHARED E shared[256];
    int v=bx();
    E x={};
    if(v<vocabW){
        for(int k=0;k<5;k++){
            const short *a=w+offsetW(v,k);
            for(int i=lane();i<1024;i+=256)
                x=x+scale(f[k*1024+i],I(a[i])+32768+I(a[(1<<24)+i])*65536);
        }
    }
    sumW(x,shared,out+v);
}
GPU void linkW(const short *w,const E *f,int right,const E *prev,E *out){
    SHARED E shared[256];
    int t=bx(),s=by_index();
    E x={};
    if(prev){
        for(int i=lane();i<1024;i+=256)x=x+prev[1024*s+i]*f[5120+i];
    }else{
        w+=U(s)*tn*N+t*1024;
        for(int i=lane();i<1024;i+=256){
            for(int k=0;k<5;k++)
                x=x+scale(f[k*1024+i],inputW(w+i,k)+(right?changeW(w+i,k):0));
        }
    }
    sumW(x,shared,out+width()*s+t);
}
GPU void valuesW(const E *table,const E *a,E *out){
    SHARED E shared[256];
    E x={};
    for(int j=lane();j<16384;j+=256)x=x+table[16384*bx()+j]*a[j];
    sumW(x,shared,out+bx());
}
#else
extern "C" U positionW(int v,int g){return offsetW(v,g);}
extern "C" bool encodeW(I x,short *w){return encodeT(x,7,w,1)&&decodeT(w,7,1)==x;}
#endif
