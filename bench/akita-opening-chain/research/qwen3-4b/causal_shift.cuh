constexpr int EVENTS=14;
using Counter=unsigned long long;

template<int N,int R,bool Prune,bool Collect>
G void long_fast(int blocks,int layer,int panels,double* score,Mail* m,const W* lut,
                 int units,U32* tags,Counter* stats,int* sample,Record rec){
    int t=blockIdx.x%T,j=threadIdx.x,n=(blocks-1)*T+t+1;
    double* start=score+blockIdx.x*T;
    int obs[R],top=INT32_MIN;
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j;
        int v=INT32_MIN;
        if(k<n){
            I z=I(start[(k/T)*HEADBLOCK+k%T]);
            if(z<INT32_MIN||z>INT32_MAX)bad(&m->err,68);
            v=int(z);
        }
        obs[i]=v;top=max(top,v);
    }
    top=reduce_max<N>(top);
    int d[R];
    #pragma unroll
    for(int i=0;i<R;i++){
        U32 v=U32(top)-U32(obs[i]);
        if(i*N+j<n&&v>=GAP)bad(&m->err,69);
        d[i]=i*N+j<n?int(min(v,U32(GAP))):GAP;
    }
    int zero=units==4096?17230:21205;
    int candidates=0;
    int s=search_gap<N,R,Prune>(lut,d,units,zero,candidates);
    int sum=0,pre=0;
    #pragma unroll
    for(int i=0;i<R;i++){
        int g=d[i]+s;
        sum+=lut[min(32768,g)];
        pre+=g?lut[min(32768,g-1)]:units+1;
    }
    sum=reduce_sum<N>(sum);pre=reduce_sum<N>(pre);
    if(sum>units||pre<=units||pre-units-1>=BASE||I(top)+s>INT32_MAX)bad(&m->err,65);
    I digest=0;
    #pragma unroll
    for(int i=0;i<R;i++)if(i*N+j<n)digest+=fingerprint(d[i]+s,i*N+j);
    digest=all(digest);
    if(!j){
        int row=rec.vi(layer*32+blockIdx.x/T,n-1);
        rec.shift[row]=top+s;rec.check[row]=digest;
    }
    if constexpr(Collect){
        if(!j){
            atomicAdd(stats+12,Counter(candidates));
            if(candidates>2048)atomicAdd(stats+13,1ull);
        }
    }
    #pragma unroll
    for(int i=0;i<R;i++){
        int k=i*N+j;
        if(k<blocks*T){
            int g=d[i]+s;
            if(k<n&&g>=GAP)bad(&m->err,16);
            int w=lut[min(32768,g)]+(k==n-1?units-sum:0);
            start[(k/T)*HEADBLOCK+k%T]=w;
            if(n==panels*T)sample[(layer*32+blockIdx.x/T)*n+k]=g;
            if constexpr(Collect){
                auto mask=__ballot_sync(FULL,g<=zero);
                if(!lane())tags[(k/32)*(32*T)+blockIdx.x]=mask;
            }
        }
    }
}

G void occupancy(const U32* tags,int n,Counter* totals){
    // Warp handles 32 consecutive queries and 32 consecutive keys.
    int sums[12]{};
    for(int i=gid();i<n;i+=stride()){
        U32 x=tags[i],y=x;
        sums[0]+=__popc(x);sums[1]+=__popc(y);
        #pragma unroll
        for(int j=1;j<=5;j++){
            int step=1<<(j-1);
            x=(x|(x>>step))&(0xffffffffu/((1u<<step)+1));
            y|=__shfl_xor_sync(FULL,y,step);
            sums[2*j]+=__popc(x);
            if(!(lane()&(2*step-1)))sums[2*j+1]+=__popc(y);
        }
    }
    for(int i=0;i<12;i++){
        int v=reduce_sum<256>(sums[i]);
        if(!threadIdx.x)atomicAdd(totals+i,Counter(v));
    }
}
template<int N,int R>
inline void invoke(int mode,cudaStream_t s,int blocks,int l,int panels,double* scores,Mail* m,const W* lut,
                   int units,U32* tags,Counter* stats,int* sample,Record rec){
    auto launch=[&](auto x,auto y){
        long_fast<N,R,decltype(x)::value,decltype(y)::value><<<32*T,N,0,s>>>(
            blocks,l,panels,scores,m,lut,units,tags,stats,sample,rec);
    };
    if(mode==0)launch(std::false_type{},std::false_type{});
    else if(mode==1)launch(std::true_type{},std::false_type{});
    else{
        launch(std::true_type{},std::true_type{});
        occupancy<<<2048,256,0,s>>>(tags,T*T*blocks,stats);
    }
}
