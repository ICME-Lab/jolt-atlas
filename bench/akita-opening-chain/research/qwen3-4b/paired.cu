// Diagnostic only. One live score panel, all previous keys, one global shift.
#include "inference.cuh"
#include "sumcheck.cuh"
#include "source.cuh"

namespace q4 {
constexpr int MAXPANELS=16,HEADBLOCK=32*T*T,PLANE=T*4096;
#include "row_shift.cuh"
G void add_head(I* state,const double* y,int scale){
    for(int i=gid();i<T*H;i+=stride())state[i]+=I(y[i])*scale;
}
#include "keep_panel.cuh"
#include "causal_shift.cuh"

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

#include "paired_proof.cuh"

int run(int argc,char** argv){
    need(argc==3,"weight, destination");
    std::string path=argv[2];
    cudaStream_t s;GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    device::Stack stack;
    auto model=prepare("device.reg",argv[1],s,stack);
    Arena a(50ull<<30);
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
    cudaEvent_t mark[2*L+3];
    for(auto& e:mark)GPU(cudaEventCreate(&e));
    printf("fixed %zu device %zu\n",a.pos,device::device_used());
    constexpr int units=4096,rep=0,mode=1;
    constexpr bool collect=false;
    for(int panels:{1,4,8,16}){
        Scope pass(a);
        a.peak=a.pos;
        int n=panels*T;
        size_t rows=size_t(A)*n;
        Record rec{n,a.get<S>(rows*128),a.get<S>(rows*32),a.get<E>(rows),a.get<E>(rows),
            a.get<E>(rows),a.get<int>(rows),a.get<I>(rows)};
        auto lut=table+(units==4096?0:GAP);
        auto audit=a.get<I>(size_t(L)*T*H);
        auto state=a.get<I>(H*n);
        auto tags=collect?a.get<U32>(T*n):nullptr;
        auto stats=a.get<Counter>(EVENTS*panels);
        GPU(cudaMemsetAsync(stats,0,sizeof(Counter)*EVENTS*panels,s));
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
                    keep_panel<<<32*T,128,0,s>>>(rec,l,b,q+b*PLANE,key+b*PLANE,value+b*PLANE,mail);
                }
                GPU(cudaEventRecord(mark[1+2*l],s));
                for(int b=0;b<panels;b++){
                    for(int j=0;j<=b;j++)
                        gemm.product(32,T,T,128,true,key+j*PLANE,q+b*PLANE,att+j*HEADBLOCK);
                    auto counts=stats+EVENTS*b;
                    if(b==0)invoke<128,8>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample,rec);
                    else if(b<4)invoke<256,16>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample,rec);
                    else if(b<8)invoke<256,32>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample,rec);
                    else invoke<256,64>(mode,s,b+1,l,panels,att,mail,lut,units,tags,counts,sample,rec);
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
        fflush(stdout);
        need(!err,"forward");
        experiment(p,gemm,rec,path,lut);
    }
    return 0;
}
} // namespace q4
int main(int argc,char** argv){
    try{return q4::run(argc,argv);}
    catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
