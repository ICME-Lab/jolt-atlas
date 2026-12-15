// I0265. Examine the actual signed planes and gain-applied weights once.
#ifdef __CUDA__
DEV void addHist(unsigned *addr,unsigned delta){
    U v;
    asm volatile("cvta.to.shared.u64 %0, %1;":"=l"(v):"l"(addr));
    asm volatile("red.shared.add.u32 [%0], %1;"::"l"(v),"r"(delta):"memory");
}
DEV void histBin(unsigned *dst,unsigned index,int t){
    unsigned mask,n;
    asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;":"=r"(mask):"r"(index));
    asm volatile("popc.b32 %0, %1;":"=r"(n):"r"(mask));
    if(!(mask&((1u<<(t&31))-1)))addHist(dst+index,n);
}
DEV void globalSum(U *addr,U value){
    asm volatile("red.global.add.u64 [%0], %1;"::"l"(addr),"l"(value):"memory");
}
GPU void widthA(const short *w,int rings,int trace,U *data,U *masses){
    SHARED unsigned hist[85],cont[8],stride[8];
    SHARED U sums[256][2];
    int t=lane(),g=by_index(),base=16*bx();
    if(t<85)hist[t]=0;
    U a=0,b=0;
    for(int i=base;i<rings&&i<base+16;i++){
        if(t<8){cont[t]=0;stride[t]=0;}
        sync();
        U ring=trace?(U((i>>10)*tn+g)*1024+(i&1023)):U(i);
        unsigned mx=0;
        #pragma unroll
        for(int k=0;k<4;k++){
            int x=w[ring*1024+t+k*256];
            unsigned m=x<0?~x:x,ab=x<0?-x:x;
            unsigned bits=x?33-__builtin_clz(m|1):0;
            if(x==-1)bits=1;
            unsigned two=ab?__builtin_ctz(ab):16;
            histBin(hist,bits,t);histBin(hist+17,two,t);
            a+=ab;b+=ab*ab;
            unsigned max0;
            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;":"=r"(max0):"r"(bits));
            if(!(t&31)){
                U addr;
                asm volatile("cvta.to.shared.u64 %0, %1;":"=l"(addr):"l"(cont+2*k+(t>>7)));
                asm volatile("red.shared.max.u32 [%0], %1;"::"l"(addr),"r"(max0):"memory");
            }
            if(bits>mx)mx=bits;
        }
        U addr;
        asm volatile("cvta.to.shared.u64 %0, %1;":"=l"(addr):"l"(stride+(t&7)));
        asm volatile("red.shared.max.u32 [%0], %1;"::"l"(addr),"r"(mx):"memory");
        sync();
        if(t<8){
            addHist(hist+34+cont[t],1);addHist(hist+68+stride[t],1);
            if(!t){
                unsigned top=0;
                for(int i=0;i<8;i++)if(cont[i]>top)top=cont[i];
                hist[51+top]++;
            }
        }
        sync();
    }
    sums[t][0]=a;sums[t][1]=b;
    for(int k=128;k;k>>=1){
        sync();
        if(t<k){sums[t][0]+=sums[t+k][0];sums[t][1]+=sums[t+k][1];}
    }
    if(t<85&&hist[t])globalSum(data+87*g+t,hist[t]);
    if(!t){
        globalSum(data+87*g+85,sums[0][0]);globalSum(data+87*g+86,sums[0][1]);
        if(trace)globalSum(masses+((base>>10)*tn+g)/8,sums[0][0]);
    }
}
#endif
