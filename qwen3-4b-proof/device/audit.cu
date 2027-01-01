#include "generate.cuh"
#include "source.cuh"

namespace q4 {
G void last(Trace x,int* y){
    for(int i=gid();i<T*H;i+=stride())y[i]=x.height(72,idx(i/H,i%H));
}
int audit(const char* weight){
    cudaStream_t s;
    GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    device::Stack weights;
    auto model=prepare("device.reg",weight,s,weights);
    Arena arena(24ull<<30);
    auto x=allocate(arena);
    Blas gemm(s,arena.get<B>(32<<20));
    auto warm=arena.get<B>(4096);
    GPU(cudaMemsetAsync(warm,0,4096,s));
    auto mat=reinterpret_cast<double*>(warm);
    gemm.product(1,16,16,16,false,mat,mat+256,mat+512);
    gemm8(gemm,16,16,16,reinterpret_cast<int8_t*>(warm),reinterpret_cast<int8_t*>(warm+256),
          reinterpret_cast<int*>(warm+512));
    GPU(cudaStreamSynchronize(s));
    auto request=arena.get<U32>(T+7);
    auto mailbox=arena.get<Mail>(1);
    auto history=arena.get<I>(size_t(L)*T*H);
    auto h=arena.get<int>(H*T);
    auto a=arena.get<Step>(1);
    Program p{{T,T-1,1},model,x,s,arena,request,mailbox};
    device::Capture batch,gen,timed;
    batch.build(s,[&]{infer(p,gemm,history);last<<<blocks(T*H),256,0,s>>>(x,h);});
    gen.build(s,[&]{step(s,model,a);});
    Program q{{T,1001,1},model,x,s,arena,request,mailbox};
    timed.build(s,[&]{infer(q,gemm);});
    printf("arena %zu used %zu\n",arena.peak,device::device_used());
    std::ifstream input("cases.txt");
    std::string name;
    int count,n;
    while(input>>name>>count>>n){
        std::vector<U32> r(T+7);
        auto ids=r.data()+6;
        for(int j=0;j<count;j++)need(bool(input>>ids[j]),"missing token");
        int from=count-1;
        if(n){
            GPU(cudaMemset(a,0,sizeof(Step)));
            GPU(cudaMemcpy(&a->prompt,&count,4,cudaMemcpyHostToDevice));
            GPU(cudaMemcpy(a->ids,ids,4*count,cudaMemcpyHostToDevice));
            auto start=Clock::now();
            for(int j=0;j<n;j++)gen.run(s);
            GPU(cudaStreamSynchronize(s));
            auto stat=device::download(&a->mail,1)[0];
            printf("generation %s %d %u %.3f\n",name.c_str(),n,stat.err,elapsed(start));fflush(stdout);
            need(!stat.err,"generator");
            GPU(cudaMemcpy(ids,a->ids,4*(n+1),cudaMemcpyDeviceToHost));
            std::ofstream dst("results/"+name+".txt");
            for(int i=0;i<=n;i++)dst<<ids[i]<<' ';
            dst<<'\n';
        }
        r[0]=2;r[1]=T-1;r[2]=T-1;
        GPU(cudaMemset(mailbox,0,sizeof(Mail)));
        GPU(cudaMemcpy(request,r.data(),r.size()*4,cudaMemcpyHostToDevice));
        auto start=Clock::now();
        batch.run(s);
        GPU(cudaStreamSynchronize(s));
        double ms=elapsed(start);
        auto stat=device::download(mailbox,1)[0];
        auto offset=device::download(x.offset,T+1);
        printf("batch %s %u %u %.3f\n",name.c_str(),stat.err,offset[T],ms);fflush(stdout);
        auto dirs=device::download(x.dirs,ST*T);
        int edits=0,banked=0,jumps=0,prev=0;
        for(auto& d:dirs){
            edits+=(d.edit[0]!=0)+(d.edit[1]!=0);
            banked+=d.bank>=0;
            jumps+=d.nj;
            prev+=d.nj!=0;
        }
        printf("dirs %s %d %d %d %d\n",name.c_str(),edits,banked,jumps,prev);
        auto top=device::download(x.top,T*20);
        std::vector<int> winners;
        int mismatch=0;
        for(int t=0;t<T;t++){
            winners.push_back(top[20*t].id);
            if(n&&t>=from&&t<n&&winners.back()!=ids[t+1]){
                if(!mismatch)printf("first_diff %d %d %d\n",t,winners.back(),ids[t+1]);
                mismatch++;
            }
        }
        printf("output %s %d %s %s\n",name.c_str(),mismatch,
            sha(device::download(h,T*H).data(),4*T*H).c_str(),sha(winners.data(),4*(T-1)).c_str());
        for(int l=0;l<L;l++){
            auto state=device::download(history+size_t(l)*T*H,T*H);
            printf("state %s %d %s\n",name.c_str(),l+1,sha(state.data(),state.size()*8).c_str());
        }
        fflush(stdout);
        if(n==T&&count==24){
            r[0]=24;r[1]=r[2]=1001;
            GPU(cudaMemcpy(request,r.data(),r.size()*4,cudaMemcpyHostToDevice));
            for(int i=0;i<6;i++){
                auto ts=Clock::now();
                timed.run(s);
                GPU(cudaStreamSynchronize(s));
                printf("forward_ms %s %.6f\n",name.c_str(),elapsed(ts));
            }
        }
    }
    need(input.eof(),"case file");
    return 0;
}
}
int main(int argc,char** argv)try{
    device::need(argc==2,"expected signed source");
    return q4::audit(argv[1]);
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
