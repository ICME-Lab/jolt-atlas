// Diagnostic only. One live score panel, all previous keys, one global shift.
#include "inference.cuh"
#include "source.cuh"

namespace q4 {
constexpr int MAXPANELS=16,HEADBLOCK=32*T*T,PLANE=T*4096;
struct Stat {double tv; int gap,previous,bothzero,fill;};

G void long_soft(int blocks,int layer,int panels,double* score,Mail* m,const W* lut,
                 int units,Stat* report,int* sample){
    int t=blockIdx.x%T,j=threadIdx.x,n=(blocks-1)*T+t+1;
    double* start=score+blockIdx.x*T;
    extern __shared__ int delta[];
    I top=INT64_MIN;
    for(int k=j;k<n;k+=256)top=max(top,I(start[(k/T)*HEADBLOCK+k%T]));
    top=maxblock(top);
    double z=0;
    // Diagnostic real normalization uses the identical rounded integer scores.
    constexpr double inv=1./(64.*11.31370849898476039*1.625*1.625);
    for(int k=j;k<n;k+=256){
        I d=top-I(start[(k/T)*HEADBLOCK+k%T]);
        if(d<0||d>INT32_MAX-32768){bad(&m->err,64);d=0;}
        delta[k]=int(d);
        z+=exp(-double(d)*inv);
    }
    z=all(z);
    int lo=-1,hi=32768;
    while(lo+1<hi){
        int mid=(lo+hi)/2;
        I sum=0;
        for(int k=j;k<n;k+=256)sum+=lut[min(GAP-1,delta[k]+mid)];
        if(all(sum)>units)lo=mid;else hi=mid;
    }
    I sum=0,pre=0,empty=0,biggest=0;
    for(int k=j;k<n;k+=256){
        int g=delta[k]+hi;
        int now=lut[min(g,GAP-1)],before=g==0?units+1:lut[min(g-1,GAP-1)];
        sum+=now;pre+=before;empty+=before==0;biggest=max(biggest,I(g));
    }
    sum=all(sum);pre=all(pre);empty=all(empty);biggest=maxblock(biggest);
    int fill=units-int(sum),prev=int(pre)-units-1;
    if(sum>units||pre<=units||top+hi<INT32_MIN||top+hi>INT32_MAX)bad(&m->err,65);
    double variation=0;
    for(int k=j;k<blocks*T;k+=256){
        int w=0;
        if(k<n){
            int g=delta[k]+hi;
            w=lut[min(g,GAP-1)]+(k==n-1?fill:0);
            variation+=fabs(double(w)/units-exp(-double(delta[k])*inv)/z);
            if(n==panels*T)sample[(layer*32+blockIdx.x/T)*n+k]=g;
        }
        start[(k/T)*HEADBLOCK+k%T]=w;
    }
    variation=all(variation);
    if(!j)report[((blocks-1)*A+layer*32)*T+blockIdx.x]={variation/2,int(biggest),prev,int(empty),fill};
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

template<class Value> Value* input(Arena& a,const char* name,size_t count){
    std::ifstream f(name,std::ios::binary);
    auto buf=device::read<Value>(f,count);
    need(f.peek()==EOF,"input size");
    auto ptr=a.get<Value>(count);
    GPU(cudaMemcpy(ptr,buf.data(),count*sizeof(Value),cudaMemcpyHostToDevice));
    return ptr;
}
template<class Value> void save(const std::string& path,const std::vector<Value>& v){
    std::ofstream f(path,std::ios::binary);
    need(bool(f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(Value))),"save results");
}

int run(int argc,char** argv){
    need(argc==3,"weight, destination");
    std::string path=argv[2];
    cudaStream_t s;GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    device::Stack stack;
    auto model=prepare("device.reg",argv[1],s,stack);
    Arena a(23ull<<30);
    auto x=allocate(a);
    Blas gemm(s,a.get<B>(32<<20));
    auto mail=a.get<Mail>(1);
    auto rot=input<S>(a,"phase.dat",size_t(2)*MAXPANELS*T*64);
    auto table=input<W>(a,"mass.dat",2*GAP);
    auto history=input<U32>(a,"history.ids",T+8);
    auto space=input<U32>(a,"space.ids",T+8);
    auto c=a.get<Constants>(1);
    GPU(cudaMemcpy(c,model.c,sizeof(Constants),cudaMemcpyDeviceToDevice));
    Model local=model;local.c=c;
    Shape h{T,1001,1};
    Program p{h,model,x,s,a,history,mail};
    GPU(cudaFuncSetAttribute(long_soft,cudaFuncAttributeMaxDynamicSharedMemorySize,MAXPANELS*T*4));
    cudaEvent_t mark[2*L+3];
    for(auto& e:mark)GPU(cudaEventCreate(&e));
    printf("fixed %zu device %zu\n",a.pos,device::device_used());
    for(int units:{4096,32768})for(int panels:{1,4,8,16}){
        Scope pass(a);
        a.peak=a.pos;
        int n=panels*T;
        auto lut=table+(units==4096?0:GAP);
        auto audit=a.get<I>(size_t(L)*T*H);
        auto state=a.get<I>(H*n);
        auto report=a.get<Stat>(A*n);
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
                    auto d=words(p,gemm,{},hv,l,false);
                    word_qkv<<<blocks(12*M),256,0,s>>>(x,l,d,mail,nullptr);
                    rotate<<<40*T,128,0,s>>>(x,local,l,mail);
                    unpack_qkv<<<blocks(PLANE),256,0,s>>>(x,model,l,q+b*PLANE,key+b*PLANE,value+b*PLANE);
                }
                GPU(cudaEventRecord(mark[1+2*l],s));
                for(int b=0;b<panels;b++){
                    for(int j=0;j<=b;j++)
                        gemm.product(32,T,T,128,true,key+j*PLANE,q+b*PLANE,att+j*HEADBLOCK);
                    long_soft<<<32*T,256,(b+1)*T*4,s>>>(b+1,l,panels,att,mail,lut,units,report,sample);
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
                    update<<<blocks(T*H),256,0,s>>>(st,y,nullptr,nullptr,nullptr,(1<<18)/units);
                }
                expand_weights<<<blocks(F*H),256,0,s>>>(base+DM*TILE,mat,F,maxima);
                for(int b=0;b<panels;b++){
                    auto st=state+b*H*T;
                    direction<true><<<T,K,0,s>>>(2*l+1,x,st,hv,mail);
                    Scope part(a);
                    auto d=words(p,gemm,{},hv,l,true);
                    word_activate<<<blocks(T*F),256,0,s>>>(x,model,l,d,scratch,mail,nullptr);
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
        printf("diagnostic %d %d %u %zu %.5f %.5f %.5f\n",n,units,err,a.peak,
            time(0,2+2*L),attms,time(1+2*L,2+2*L));
        auto dest=path+"/"+std::to_string(n)+"-"+std::to_string(units);
        auto ids=device::download(chosen,n);
        save(dest+".ids",ids);
        if(panels==1&&units==4096)save(dest+".rows",device::download(sample,A*n));
        for(int l=0;l<L;l++){
            auto v=device::download(audit+size_t(l)*T*H,T*H);
            printf("prefix %d %d %d %s\n",n,units,l+1,sha(v.data(),v.size()*8).c_str());
        }
        auto gaps=device::download(sample,A*n);
        // Keep every eighth head as a portable independent TV check.
        std::vector<int> auditg;
        for(int i=0;i<A;i+=8)auditg.insert(auditg.end(),gaps.begin()+i*n,gaps.begin()+(i+1)*n);
        save(dest+".gaps",auditg);
        for(int b=0;b<panels;b++){
            auto r=device::download(report+b*A*T,A*T);
            int gap=0,prev=0,peak=0,over=0,unfit=0,full=0;
            I zero=0,slack=0;
            double total=0,last=0;
            std::vector<double> tv;
            for(int i=0;i<A*T;i++){
                auto& x=r[i];
                total+=x.tv;tv.push_back(x.tv);
                if(i%T==T-1)last+=x.tv;
                gap=std::max(gap,x.gap);prev=std::max(prev,x.previous);
                over+=x.gap>=GAP;unfit+=x.previous>=BASE;
                peak=std::max(peak,x.fill);full+=x.fill==units;
                zero+=x.bothzero;slack+=x.fill;
            }
            int pos=A*T*95/100;
            std::nth_element(tv.begin(),tv.begin()+pos,tv.end());
            printf("panel %d %d %d %d %d %d %d %d %d %lld %lld %.12f %.12f %.12f %.12f\n",
                n,units,b+1,gap,over,prev,unfit,peak,full,(long long)zero,(long long)slack,
                total/(A*T),tv[pos],*std::max_element(tv.begin(),tv.end()),last/A);
            if(b==panels-1)for(int i=0;i<A;i+=8)
                printf("sample %d %d %d %.14f\n",n,units,i,r[(i+1)*T-1].tv);
        }
        fflush(stdout);
    }
    return 0;
}
} // namespace q4
int main(int argc,char** argv){
    try{return q4::run(argc,argv);}
    catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
