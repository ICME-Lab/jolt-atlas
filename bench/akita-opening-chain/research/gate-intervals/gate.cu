// Three lookups per hidden unit. Gate words occupy the old wide key plus one signed plane.
struct CodeG {int a,b,t;};
DEV CodeG encodeG(I g){
    if(-32512<=g && g<32512)return {int(g),0,0};
    int v=g<0?int(-1-g):int(g);
    int b=1;
    while(b<32&&v>=98176*b-256)b*=2;
    if(b==32&&v>=98176*32-256)b=43;
    int base=b==43?-27264:-256;
    int a=base+(v-base)%b, t=(v-base)/b-65536;
    return g<0?CodeG{-1-a,-b,t}:CodeG{a,b,t};
}
DEV int indexG(int a,int b){
    if(!b)return 65408+a+32512;
    int d=b<0?-b:b;
    int at=130432+2*(d==43?63:d-1);
    int base=d==43?-27264:-256;
    return at+(b<0?d-1-a:a)-base;
}
DEV E entryG(const E *w,const int *p){
    return scale(w[0],p[0])+scale(w[1],p[1])+scale(w[2],p[2])+scale(w[3],p[3]);
}
#ifdef __CUDA__
GPU void tableG(const E *w,const int *raw,E *table){
    int i=bx()*256+lane();
    table[i]=entryG(w,raw+4*i);
}
GPU void sealG(short *w,const int *raw,int *flag){
    int k=bx()>>12, j=(bx()&4095)*256+lane();
    w+=U(by_index())*tn*N+j;
    short *p=w+(28+2*k)*N;
    I g=decodeT(p,12+k,N)+128;
    if(g< -4194304||g>=4194304){badT(flag);return;}
    CodeG x=encodeG(g);
    int ix=indexG(x.a,x.b);
    if(ix<65408||ix>=130644||x.t< -32768||x.t>=32640||
       x.a+I(x.b)*(65536+x.t)!=g){badT(flag);return;}
    const int *row=raw+ix*4;
    if(row[0]!=1||row[1]!=x.a||row[2]!=x.b||row[3]!=w[(106+k)*N]||w[(60+k)*N]>=32640)
        badT(flag);
    p[0]=short(x.a);
    p[N]=short(x.b);
    w[(158+k)*N]=short(x.t);
}
GPU void keysG(const short *w,int *keys){
    int s=by_index(),k=bx()>>12,j=(bx()&4095)*256+lane();
    w+=U(s)*tn*N+j;
    keys+=U(s)*leaves+k*N+j;
    keys[0]=indexG(w[(28+2*k)*N],w[(29+2*k)*N]);
    keys[16*N]=32768+w[(158+k)*N];
    keys[32*N]=32768+w[(60+k)*N];
    keys[48*N]=-1;
}
#else
extern "C" int testG(const int *raw){
    for(int g=-4194304;g<4194304;g++){
        CodeG x=encodeG(g);
        int i=indexG(x.a,x.b);
        if(i<65408||i>=130644||x.t< -32768||x.t>=32640||g!=x.a+x.b*(65536+x.t)||
            raw[4*i+1]!=x.a||raw[4*i+2]!=x.b)return g+4194304;
    }
    return -1;
}
extern "C" void checkG(const E *w,const int *p,E *word){
    *word=entryG(w,p);
}
#endif
