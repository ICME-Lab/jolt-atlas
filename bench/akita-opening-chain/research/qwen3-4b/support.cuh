// Diagnostic only. One live score panel, all previous keys, one global shift.
#include "inference.cuh"
#include "source.cuh"

namespace q4 {
constexpr int MAXPANELS=16,HEADBLOCK=32*T*T,PLANE=T*4096;
template<int N> D int reduce_max(int a){
    int v=__reduce_max_sync(FULL,a);
    if constexpr(N==32)return v;
    else{
        __shared__ int part[N/32];
        __syncthreads();
        if(!lane())part[threadIdx.x/32]=v;
        __syncthreads();
        return __reduce_max_sync(FULL,lane()<N/32?part[lane()]:INT32_MIN);
    }
}
template<int N,int R,bool Prune>
D int search_gap(const W* lut,int (&d)[R],int units,int zero,int& candidates){
    int z=total_at<N>(lut,d,0);
    if(z<=units)return 0;
    int lo=0,hi=zero;
    if constexpr(Prune){
        int proposal=int(1912.f*__logf(float(z)/units))-(units==4096?192:48);
        proposal=max(1,min(hi-1,proposal));
        if(total_at<N>(lut,d,proposal)>units)lo=proposal;else hi=proposal;
        constexpr int CAP=2048;
        __shared__ W live[CAP];
        __shared__ int count;
        if(!threadIdx.x)count=0;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<R;i++){
            bool keep=d[i]+lo<zero;
            U32 mask=__ballot_sync(FULL,keep);
            if(mask){
                int start=!lane()?atomicAdd(&count,__popc(mask)):0;
                int slot=__shfl_sync(FULL,start,0)+__popc(mask&((1u<<lane())-1u));
                if(keep&&slot<CAP)live[slot]=W(d[i]);
            }
        }
        __syncthreads();
        candidates=count;
        if(count<=CAP){
            int kept[CAP/N];
            #pragma unroll
            for(int i=0;i<CAP/N;i++){
                int j=i*N+threadIdx.x;
                kept[i]=j<count?live[j]:32768;
            }
            if(count<=N*2){
                int two[2]={kept[0],kept[1]};
                return tighten<N>(lut,two,units,lo,hi);
            }
            return tighten<N>(lut,kept,units,lo,hi);
        }
    }
    return tighten<N>(lut,d,units,lo,hi);
}

using Counter=unsigned long long;

template<int N,int R,bool Prune,bool Collect>
G void long_fast(int blocks,int layer,int panels,double* score,Mail* m,const W* lut,
                 int units,U32* tags,Counter* stats,int* sample){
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
                tags[size_t(blockIdx.x)*blocks*T+k]=k<n&&g<=zero?g+1:0;
            }
        }
    }
}

constexpr int LEVELS=8, BATCHES=288, METRICS=16;
constexpr int STATLEN=16+LEVELS*BATCHES*METRICS;

// 14 number-of-chunks columns, 1 number of nonempty bins, 1 number of records.
// One query per CTA. Tags carry 1 + gap including the last predecessor-only key.
G void occupancy(const U32* tags,int blocks,int layer,int n,const W* lut,int units,
                 Counter* totals,Mail* m){
    __shared__ U32 keys[4096],counts[4096],small[LEVELS*METRICS];
    int head=layer*32+blockIdx.x/T,row=(blocks-1)*T+blockIdx.x%T;
    int j=threadIdx.x;
    for(int z=j;z<4096;z+=256)keys[z]=counts[z]=0;
    if(j<LEVELS*METRICS)small[j]=0;
    __syncthreads();
    int bottom=0;
    for(int k=j;k<=row;k+=256){
        int t=tags[size_t(blockIdx.x)*blocks*T+k];
        if(!t)continue;
        int level=__clz(unsigned(row^k))-__clz(unsigned(n-1));
        if(k==row||level>=LEVELS){bottom++;continue;}
        int g=t-1,e=lut[g],d=(g?lut[g-1]:units+1)-e;
        U32 raw=(level<<21)|(e<<5)|d;
        if(!raw||e>units||d<0||d>31){bad(&m->err,71);continue;}
        int slot=(raw*2654435769u)>>20;
        for(int a=0;a<4096;a++){
            auto before=atomicCAS(keys+slot,0u,raw);
            if(!before||before==raw){atomicAdd(counts+slot,1u);break;}
            if(a==4095)bad(&m->err,72);
            slot=(slot+1)&4095;
        }
    }
    __syncthreads();
    int tail=reduce_sum<256>(bottom);
    if(!j)atomicAdd(totals,Counter(tail));
    for(int a=j;a<4096;a+=256){
        U32 c=counts[a];
        if(!c)continue;
        U32* s=small+(keys[a]>>21)*METRICS;
        atomicAdd(s+14,1u);atomicAdd(s+15,c);
        for(;c;c&=c-1)atomicAdd(s+__ffs(c)-1,1u);
    }
    __syncthreads();
    if(j<LEVELS*METRICS&&small[j]){
        int level=j/METRICS,w=n>>(level+1),ng=min(65536/w,(1<<28)/(w*w));
        int batch=(head*(n/(2*w))+row/(2*w))/ng;
        if(batch>=BATCHES)bad(&m->err,73);
        else atomicAdd(totals+16+METRICS*(level*BATCHES+batch)+j%METRICS,Counter(small[j]));
    }
}
template<int N,int R>
inline void invoke(int mode,cudaStream_t s,int blocks,int l,int panels,double* scores,Mail* m,const W* lut,
                   int units,U32* tags,Counter* stats,int* sample){
    auto launch=[&](auto x,auto y){
        long_fast<N,R,decltype(x)::value,decltype(y)::value><<<32*T,N,0,s>>>(
            blocks,l,panels,scores,m,lut,units,tags,stats,sample);
    };
    if(mode==0)launch(std::false_type{},std::false_type{});
    else if(mode==1)launch(std::true_type{},std::false_type{});
    else{
        launch(std::true_type{},std::true_type{});
        occupancy<<<32*T,256,0,s>>>(tags,blocks,l,panels*T,lut,units,stats,m);
    }
}

G void add_head(I* state,const double* y,int scale){
    for(int i=gid();i<T*H;i+=stride())state[i]+=I(y[i])*scale;
}

G void concentrate(WeightedBins bin,int n){
    for(int i=gid();i<n;i+=stride()){
        E v{modulus-1-(i&31),modulus-1-U(i)*987654321u};
        bin.put(0,v);
    }
}
G void decode_hot(WeightedBins bin,E* result){*result=bin.at(0);}
inline void check_hot(Program& p){
    Scope trial(p.a);
    constexpr int n=(1<<22)+13;
    Z a=0,b=0;
    for(int i=0;i<n;i++){
        a+=modulus-1-(i&31);b+=modulus-1-U(i)*987654321u;
    }
    auto v=p.a.get<E>(1);
    for(int mode=0;mode<=2;mode++){
        WeightedBins bin{empty(p,1,false),mode,mode};
        concentrate<<<4096,256,0,p.s>>>(bin,n);
        decode_hot<<<1,1,0,p.s>>>(bin,v);
        GPU(cudaStreamSynchronize(p.s));
        E x=device::download(v,1)[0];
        need(x.c0==U(a%modulus)&&x.c1==U(b%modulus),"credit reconstruction");
        printf("hot %d %d %llu %llu\n",mode,n,Word(x.c0),Word(x.c1));
    }
}

G void greedy_ids(const double* logits,int* result){
    int t=blockIdx.x;
    I best=INT64_MIN;
    for(int i=threadIdx.x;i<V;i+=K){
        I z=(I(logits[t*PAD+i])+UNIT/2)>>22;
        best=max(best,z*PAD-i);
    }
    best=maxblock(best);
    if(!threadIdx.x)result[t]=int((-best%PAD+PAD)%PAD);
}

template<class Value> Value* panel_input(Arena& a,const char* name,size_t count){
    std::ifstream f(name,std::ios::binary);
    auto buf=device::read<Value>(f,count);
    need(f.peek()==EOF,"input size");
    auto ptr=a.get<Value>(count);
    GPU(cudaMemcpy(ptr,buf.data(),count*sizeof(Value),cudaMemcpyHostToDevice));
    return ptr;
}
int support(int argc,char** argv){
    need(argc==3,"weight, destination");
    setbuf(stdout,nullptr);
    cudaStream_t s;GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    device::Stack stack;
    auto model=prepare("device.reg",argv[1],s,stack);
    Arena a(28ull<<30);
    auto x=allocate(a);
    Blas gemm(s,a.get<B>(32<<20));
    auto mail=a.get<Mail>(1);
    auto rot=panel_input<S>(a,"phase.dat",size_t(2)*MAXPANELS*T*64);
    auto table=panel_input<W>(a,"mass.dat",2*GAP);
    auto history=panel_input<U32>(a,"history.ids",T+8);
    auto space=panel_input<U32>(a,"space.ids",T+8);
    auto c=a.get<Constants>(1);
    GPU(cudaMemcpy(c,model.c,sizeof(Constants),cudaMemcpyDeviceToDevice));
    Model local=model;local.c=c;
    Shape h{T,1001,1};
    Program p{h,model,x,s,a,history,mail};
    check_hot(p);
    cudaEvent_t mark[2*L+3];
    for(auto& e:mark)GPU(cudaEventCreate(&e));
    printf("fixed %zu device %zu\n",a.pos,device::device_used());
    for(int units:{4096,32768})for(int panels:{1,4,8,16})
    {
        constexpr int rep=0,mode=2;
        Scope pass(a);
        a.peak=a.pos;
        int n=panels*T;
        auto lut=table+(units==4096?0:GAP);
        auto audit=a.get<I>(size_t(L)*T*H);
        auto state=a.get<I>(H*n);
        auto tags=a.get<U32>(size_t(32*T)*n);
        auto stats=a.get<Counter>(STATLEN);
        GPU(cudaMemsetAsync(stats,0,sizeof(Counter)*STATLEN,s));
        auto sample=a.get<int>(A*n);
        auto chosen=a.get<int>(n);
        auto hv=a.get<double>(H*T);
        auto w=a.get<double>(PAD*H);
        expand_weights<<<blocks(PAD*H),256,0,s>>>(model.w,w,PAD,nullptr);
        GPU(cudaMemsetAsync(mail,0,sizeof(Mail),s));
        GPU(cudaEventRecord(mark[0],s));
        for(int b=0;b<panels;b++)
            embed<<<blocks(T*H),256,0,s>>>(h,model,b%2?space:history,state+b*T*H,mail);
        {
            Scope tmp(a);
            auto q=a.get<double>(PLANE*panels);
            auto key=a.get<double>(PLANE*panels);
            auto value=a.get<double>(PLANE*panels);
            auto att=a.get<double>(HEADBLOCK*panels);
            auto y=a.get<double>(2*F*T);
            auto scratch=a.get<double>(T*F);
            auto mat=a.get<double>(F*H);
            auto maxima=a.get<int>(F);
            auto redo=a.get<B>(T);
            for(int l=0;l<L;l++){
                auto base=model.w+size_t(MD+STRIP*l)*TILE;
                for(int b=0;b<panels;b++){
                    for(int r=0;r<2;r++)GPU(cudaMemcpyAsync(c->phase[r],rot+(r*MAXPANELS+b)*T*64,
                        T*64*2,cudaMemcpyDeviceToDevice,s));
                    direction<true><<<T,K,0,s>>>(2*l,x,state+b*T*H,hv,mail);
                    Scope part(a);
                    auto d=words(p,gemm,hv,l,false);
                    word_qkv<<<blocks(12*M),256,0,s>>>(x,l,d,mail);
                    rotate<<<40*T,128,0,s>>>(x,local,l,mail);
                    unpack_qkv<<<blocks(PLANE),256,0,s>>>(x,model,l,q+b*PLANE,key+b*PLANE,value+b*PLANE);
                }
                GPU(cudaEventRecord(mark[1+2*l],s));
                for(int b=0;b<panels;b++){
                    for(int j=0;j<=b;j++)
                        gemm.product(32,T,T,128,true,key+j*PLANE,q+b*PLANE,att+j*HEADBLOCK);
                    auto counts=stats;
                    if(b==0)invoke<128,8>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample);
                    else if(b<4)invoke<256,16>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample);
                    else if(b<8)invoke<256,32>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample);
                    else invoke<256,64>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample);
                    for(int j=0;j<=b;j++)
                        Blas::test(cublasDgemmStridedBatched(gemm.handle,CUBLAS_OP_N,CUBLAS_OP_N,
                            128,T,T,&gemm.one,value+j*PLANE,128,128*T,att+j*HEADBLOCK,T,T*T,
                            j?&gemm.one:&gemm.zero,y,128,128*T,32));
                    transpose_heads<<<blocks(PLANE),256,0,s>>>(y,q+b*PLANE);
                }
                GPU(cudaEventRecord(mark[2+2*l],s));
                expand_weights<<<blocks(4096*H),256,0,s>>>(base+OM*TILE,mat,4096,nullptr);
                for(int b=0;b<panels;b++){
                    auto st=state+b*H*T;
                    gemm.product(1,H,T,4096,false,mat,q+b*PLANE,y);
                    add_head<<<blocks(T*H),256,0,s>>>(st,y,(1<<18)/units);
                }
                expand_weights<<<blocks(F*H),256,0,s>>>(base+DM*TILE,mat,F,maxima);
                for(int b=0;b<panels;b++){
                    auto st=state+b*H*T;
                    direction<true><<<T,K,0,s>>>(2*l+1,x,st,hv,mail);
                    Scope part(a);
                    auto d=words(p,gemm,hv,l,true);
                    word_activate<<<blocks(T*F),256,0,s>>>(x,model,l,d,scratch);
                    guard_down<<<T,256,0,s>>>(scratch,maxima,redo);
                    gemm.product(1,H,T,F,false,mat,scratch,y);
                    update<<<blocks(T*H),256,0,s>>>(st,y,base+DM*TILE,scratch,redo);
                }
                GPU(cudaMemcpyAsync(audit+size_t(l)*H*T,state,size_t(H)*T*8,cudaMemcpyDeviceToDevice,s));
            }
        }
        GPU(cudaEventRecord(mark[1+2*L],s));
        auto output=a.get<double>(PAD*T);
        for(int b=0;b<panels;b++){
            direction<true><<<T,K,0,s>>>(72,x,state+b*T*H,hv,mail);
            readout_input<<<blocks(H*T),256,0,s>>>(h,x,model,hv);
            gemm.product(1,PAD,T,H,true,w,hv,output);
            greedy_ids<<<T,K,0,s>>>(output,chosen+b*T);
        }
        GPU(cudaEventRecord(mark[2+2*L],s));
        GPU(cudaStreamSynchronize(s));
        auto time=[&](int i,int j){float ms;GPU(cudaEventElapsedTime(&ms,mark[i],mark[j]));return ms;};
        double attms=0;
        for(int l=0;l<L;l++)attms+=time(1+2*l,2+2*l);
        auto err=device::download(mail,1)[0].err;
        printf("timing %d %d %d %d %u %zu %.5f %.5f %.5f\n",n,units,rep,mode,err,a.peak,
            time(0,2+2*L),attms,time(1+2*L,2+2*L));
        auto ids=device::download(chosen,n);
        auto gaps=device::download(sample,A*n);
        std::vector<int> auditg;
        for(int i=0;i<A;i+=8)auditg.insert(auditg.end(),gaps.begin()+i*n,gaps.begin()+(i+1)*n);
        printf("check %d %d %d %s %s %s\n",n,units,rep,sha(ids.data(),n*4).c_str(),
            sha(auditg.data(),auditg.size()*4).c_str(),sha(gaps.data(),gaps.size()*4).c_str());
        if(rep<2)for(int l=0;l<L;l++){
            auto v=device::download(audit+size_t(l)*T*H,T*H);
            printf("prefix %d %d %d %d %s\n",n,units,rep,l+1,sha(v.data(),v.size()*8).c_str());
        }
        need(!err,"support diagnostic");
        auto r=device::download(stats,STATLEN);
        printf("bottom %d %d %llu %llu %llu\n",n,units,r[0],r[12],r[13]);
        for(int l=0;l<LEVELS;l++)for(int b=0;b<BATCHES;b++){
            auto row=r.data()+16+METRICS*(l*BATCHES+b);
            if(row[15]){
                printf("chunk %d %d %d %d",n,units,l,b);
                for(int j=0;j<METRICS;j++)printf(" %llu",row[j]);
                printf("\n");
            }
        }
        fflush(stdout);
    }
    return 0;
}
} // namespace q4
