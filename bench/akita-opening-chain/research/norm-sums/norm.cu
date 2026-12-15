// I0263. Signed radix conversion before any weighted leaf is produced.
DEV I highN(const short *w,int pitch){return I(w[pitch])+54073*I(w[2*pitch])-33390077;}
DEV I readN(const short *w,int pitch){return w[0]+16384*highN(w,pitch);}
DEV int atN(int k){return (k<5?143:13)+3*(k%5);}
DEV int clipN(int k){return (k<5?91:101)+k%5;}
DEV bool digitN(I x,I rc,int g,int c,short *dst,short *out,int pitch,I &Y,I &delta){
    if(x< -547599908735LL||x>547599908735LL||g< -4160||g>4160)return false;
    I y=(x+8192)>>14;
    if(y>33422845)y=33422845;
    if(y< -33422845)y=-33422845;
    int h=(y+33422845)/54073;
    if(h>1235)h=1235;
    I z=x-16384*y,b=y-54073*h+33390077;
    dst[0]=short(z);dst[pitch]=short(b);dst[2*pitch]=short(h);
    Y+=y*y;delta+=z*(z+32768*y);
    I a=x*rc+(1LL<<31);
    out[0]=short(g);
    out[pitch]=short((a&65535)-32768);
    out[2*pitch]=short(((a>>16)&65535)-32768);
    return readN(dst,pitch)==x&&z>=-16255&&z<=16255&&(a>>32)==g&&
        (g< -2047?-2047:g>2047?2047:g)==c;
}
DEV int keyN(int i,int z,int b,int h,int g,int lo,int hi){
    return i==0?65536+16255+z:i==1?32768+b:i==2?98047+h:
        i==3?99283+4160+g:i==4?32768+lo:32768+hi;
}
#ifdef __CUDA__
GPU void encodeN(short *w,const I *rc,const short *quot,I *rows,int *flag){
    SHARED I a[4][256];
    int s=by_index(),t=bx(),id=lane();
    w+=U(s)*tn*N+t*1024;
    I u[4]={};
    for(int j=id;j<1024;j+=256){
        short *v=w+j;
        for(int k=0;k<5;k++){
            I X=decodeT(v+(143+3*k)*N,7,N);
            I M=X+decodeT(v+(13+3*k)*N,7,N);
            for(int b=0;b<2;b++){
                int i=5*b+k,pos=(2*s+b)*1024+t;
                if(!digitN(b?M:X,rc[pos],quot[pos*5120+k*1024+j],v[clipN(i)*N],
                    v+atN(i)*N,v+(194+3*i)*N,N,u[2*b],u[2*b+1]))badT(flag);
            }
        }
    }
    for(int i=0;i<4;i++)a[i][id]=u[i];
    for(int n=128;n;n>>=1){
        sync();
        if(id<n)for(int i=0;i<4;i++)a[i][id]+=a[i][id+n];
    }
    sync();
    if(id<4)rows[2*((2*s+(id>>1))*1024+t)+(id&1)]=a[id][0];
}
GPU void keysN(const short *w,int *keys){
    int s=by_index(),k=bx()>>12,j=(bx()&4095)*256+lane();
    w+=U(s)*tn*N+j;
    keys+=U(s)*leaves+6*k*N+j;
    const short *x=w+atN(k)*N,*a=w+(194+3*k)*N;
    for(int i=0;i<6;i++)keys[i*N]=keyN(i,x[0],x[N],x[2*N],a[0],a[N],a[2*N]);
    if(k<4)keys[(60-5*k)*N]=99283+4160+w[(96+k)*N];
}
GPU void histTyped(const int *keys,unsigned *bins,int roles){
    int s=by_index();
    bins+=s*(bins17+1);
    keys+=U(s)*leaves;
    for(int i=bx()*256+lane();i<roles*N;i+=width()*256){
        unsigned k=keys[i],mask,n;
        if(k>=bins17)k=bins17;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;":"=r"(mask):"r"(k));
        asm volatile("popc.b32 %0, %1;":"=r"(n):"r"(mask));
        if(!(mask&((1u<<(lane()&31))-1)))
            asm volatile("red.global.add.u32 [%0], %1;"::"l"(bins+k),"r"(n):"memory");
    }
}
#else
extern "C" int testN(const I *x,const I *q,short *v,int *keys,I *labels,int n){
    I Y=0,d=0;
    for(int j=0;j<n;j++){
        short *w=v+6*j;
        if(!digitN(x[j],q[0],q[1+j],q[1+n+j],w,w+3,1,Y,d))return j;
        for(int i=0;i<6;i++)keys[6*j+i]=keyN(i,w[0],w[1],w[2],w[3],w[4],w[5]);
    }
    labels[0]=Y;labels[1]=d;
    return -1;
}
#endif
