// The measured transaction uses a single upload, a fixed sequence of graphs,
// a packet copied by the device into mapped host memory and a single wait.
#include "trace.cuh"
#include "source.cuh"

namespace q4 {
constexpr size_t REQUEST=(T+8)*4;
std::vector<B> file(const std::string& path,size_t n){
    std::ifstream f(path,std::ios::binary);
    auto b=device::read<B>(f,n);
    need(f.peek()==EOF,"unexpected file size");return b;
}

struct Graphs {
    device::Capture forward,lead,range,prefix,scores,lookup,moments,mat,trace,pack,next,send;
};
constexpr int PHASES=13,SUFFIX=9;
const char* names[PHASES]={"upload","forward","lead","range","prefix","exact","lookup","moments",
                          "matrix","trace","openings","pack","return"};
int run(int argc,char** argv){
    need(argc>=9&&argc%2==1,
        "author WEIGHTS REG LIVE RESP KEEP [pair-]single|split INPUT OUTPUT [INPUT OUTPUT ...]");
    auto t0=Clock::now();
    Shape h{std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5])};
    need(h.t>0&&h.t<=T&&h.r>=1&&h.r<=h.t&&(h.keep==1||h.keep==20),"request shape");
    std::string method_name=argv[6];
    bool paired=method_name.rfind("pair-",0)==0;
    if(paired)method_name.erase(0,5);
    bool single=method_name=="single";
    need(single||method_name=="split","unknown bins");
    printf("shape %d %d %d %s\n",h.t,h.r,h.keep,argv[6]);
    cudaStream_t s;
    GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto base=device::device_used();
    device::Stack model,trace,late;
    auto m=prepare(argv[2],argv[1],s,model);
    trace.build(30,device::alloc<S>(NSIGNED),s,NSIGNED);
    late.build(26,device::alloc<S>(8*CELLS),s,8*CELLS);
    device::Stack* groups[]={&late,&trace,&model};
    for(auto g:groups)need(g->image.public_coefficients==32,"commitment width");
    GPU(cudaStreamSynchronize(s));
    auto persistent=device::device_used()-base;
    Arena a(size_t(39)<<30);
    auto ids=a.get<unsigned>(T+8);
    auto mailbox=a.get<Mail>(1);
    Program p{h,m,allocate(a),s,a,ids,mailbox,a.get<B>(MAX_PUBLIC),a.get<E>(MAX_FIELDS),
              a.get<E>(12*1024*1024)};
    Blas blas(s,a.get<B>(32<<20));
    auto packet=a.get<B>(MAX_BYTES);
    B *host{},*mapped{},*request{};
    GPU(cudaHostAlloc(&host,MAX_BYTES+8,cudaHostAllocMapped));
    GPU(cudaHostGetDevicePointer(&mapped,host,0));
    GPU(cudaHostAlloc(&request,REQUEST,cudaHostAllocDefault));
    auto status=reinterpret_cast<unsigned*>(host+MAX_BYTES);
    auto warm=reinterpret_cast<double*>(packet);
    GPU(cudaMemsetAsync(warm,0,4096,s));
    blas.product(1,16,16,16,false,warm,warm+256,warm+512);
    GPU(cudaStreamSynchronize(s));
    printf("loaded %.6f %zu %zu\n",elapsed(t0),persistent,a.capacity);
    auto t1=Clock::now();
    bool packed=std::getenv("Q4_GLOBAL")==nullptr;
    if(packed)GPU(cudaFuncSetAttribute(count_words,cudaFuncAttributeMaxDynamicSharedMemorySize,131072));
    Graphs g;
    Query q[3]{};Forms f{};Keys keys{};
    auto src=static_cast<const S*>(trace.source);
    g.forward.build(s,[&]{
        GPU(cudaMemsetAsync(mailbox,0,sizeof(Mail),s));
        infer(p,blas);
    });
    g.lead.build(s,[&]{keys=advice(p,trace,packed);});
    g.range.build(s,[&]{f.r=ranges(p,src);});
    g.prefix.build(s,[&]{f.a=directions(p,f.r);});
    g.scores.build(s,[&]{f.e=exact(p,single);});
    g.lookup.build(s,[&]{f.test=make_test(p,f.a,keys);f.o=lookup(p,f.test,late,single,q[0]);});
    auto lookup_peak=a.peak;
    g.moments.build(s,[&]{f.m=moments(p,f.r,f.o);});
    g.mat.build(s,[&]{f.q=matrix(p,f.r,f.e,f.test,f.o,single,q+2);});
    g.trace.build(s,[&]{q[1]=trace_end(p,f,src);bind_all(p,groups,q);});
    printf("watermarks %zu %zu\n",lookup_peak,a.peak);
    g.pack.build(s,[&]{
        Output out{packet,mailbox,p.head,p.fields,p.nf,{},paired};
        for(int i=0;i<3;i++){
            auto graph=groups[i]->graph;
            out.native[i]={opening_records(graph),opening_bytes(graph),opening_capacity(graph)};
        }
        pack_result<<<4096,256,0,s>>>(out);
    });
    if(paired)g.next.build(s,[&]{next_lane<<<1,1,0,s>>>(packet,mailbox);});
    g.send.build(s,[&]{
        return_packet<<<4096,256,0,s>>>(packet,mailbox,mapped,reinterpret_cast<unsigned*>(mapped+MAX_BYTES));
    });
    GPU(cudaGetLastError());
    const int phases=PHASES+(paired?SUFFIX:0);
    cudaEvent_t event[PHASES+SUFFIX+1];
    for(auto& v:event)GPU(cudaEventCreate(&v));
    printf("ready %.6f %zu %zu %d %d\n",elapsed(t1),device::device_used()-base,a.peak,p.nf,p.nc);
    bool overlap=std::getenv("Q4_SERIAL")==nullptr;
    cudaStream_t side[2]{};
    cudaEvent_t done[2]{};
    if(overlap)for(int i=0;i<2;i++){
        GPU(cudaStreamCreateWithFlags(&side[i],cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming));
    }
    int failed=0;
    for(int step=7;step<argc;step+=2){
        auto input=file(argv[step],REQUEST);
        memcpy(request,input.data(),input.size());
        status[0]=0;status[1]=~0u;
        // No host decision, transfer of intermediate state or transcript
        // work until the GPU has returned all bytes and the final status.
        auto start=Clock::now();
        int idx=0;
        auto mark=[&](){GPU(cudaEventRecord(event[idx++],s));};
        mark();
        GPU(cudaMemcpyAsync(ids,request,REQUEST,cudaMemcpyHostToDevice,s));
        mark();g.forward.run(s);mark();g.lead.run(s);mark();
        auto suffix=[&](){
            g.range.run(s);mark();g.prefix.run(s);mark();g.scores.run(s);mark();
            g.lookup.run(s);mark();g.moments.run(s);mark();g.mat.run(s);mark();g.trace.run(s);mark();
            if(overlap){
                // Each plan has its own source, challenges, scratch and output.
                // The trace graph binds all three queries before any of them run.
                for(int i=0;i<2;i++){
                    GPU(cudaStreamWaitEvent(side[i],event[idx-1],0));
                    groups[i]->open(side[i]);
                    GPU(cudaEventRecord(done[i],side[i]));
                }
                groups[2]->open(s);
                for(auto v:done)GPU(cudaStreamWaitEvent(s,v,0));
            }else for(auto group:groups)group->open(s);
            mark();g.pack.run(s);mark();
        };
        suffix();
        if(paired){g.next.run(s);suffix();}
        g.send.run(s);mark();
        GPU(cudaStreamSynchronize(s));
        auto ms=elapsed(start);
        need(idx==phases+1,"event count");
        printf("replay %d %.6f %u %u %zu\n",(step-7)/2,ms,status[0],status[1],device::device_used()-base);
        for(int i=0;i<phases;i++){
            float delta{};
            GPU(cudaEventElapsedTime(&delta,event[i],event[i+1]));
            int j=i==phases-1?PHASES-1:i>=PHASES-1?i-SUFFIX:i;
            printf("phase %s%s %.6f\n",j!=i&&i!=phases-1?"second_":"",names[j],delta);
        }
        if(status[1]||!status[0]||status[0]>MAX_BYTES){
            if(status[1]>=32&&status[1]<=34)groups[status[1]-32]->diagnose();
            failed=1;continue;
        }
        auto f_out=std::fopen(argv[step+1],"wbx");
        need(f_out!=nullptr,"cannot create new proof file");
        auto bytes=std::fwrite(host,1,status[0],f_out);
        need(std::fclose(f_out)==0 && bytes==status[0],"output write");
    }
    if(overlap)for(int i=0;i<2;i++){
        GPU(cudaStreamDestroy(side[i]));
        GPU(cudaEventDestroy(done[i]));
    }
    for(auto v:event)GPU(cudaEventDestroy(v));
    GPU(cudaFreeHost(host)); GPU(cudaFreeHost(request));
    GPU(cudaStreamDestroy(s));
    return failed;
}
} // namespace q4

int main(int argc,char** argv) try {
    setbuf(stdout,nullptr);
    return q4::run(argc,argv);
} catch(const std::exception& e){
    fprintf(stderr,"author: %s\n",e.what());
    return 1;
}
