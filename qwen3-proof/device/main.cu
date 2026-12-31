// Prepared once per shape. The online host only transports a fixed-size
// request, enqueues the prepared graphs, waits once and consumes the result.
#include <climits>
#include "linear.cuh"
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);

namespace q3 {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
std::string digest(const std::vector<B>& data){
    B md[32];char hex[65];
    need(SHA256(data.data(),data.size(),md)!=nullptr,"SHA256");
    for(int i=0;i<32;i++)std::snprintf(hex+2*i,3,"%02x",md[i]);
    return std::string(hex,64);
}
std::vector<B> file(const std::string& path,size_t n){
    std::ifstream f(path,std::ios::binary);
    auto b=device::read<B>(f,n);
    need(f.peek()==EOF,"unexpected file size");return b;
}
Model prepare(const std::string& folder,const std::string& reg,const std::string& pin,
              device::Stack& model,cudaStream_t s,bool narrow){
    constexpr int tag=15+64;
    constexpr int rad=tag+sizeof(Constants),commit=rad+EMB*K*2;
    auto record=file(reg,commit+256);
    need(digest(record)==pin && !memcmp(record.data(),"Q3once24-reg-G",15),"registration");
    auto t=Clock::now();
    auto bytes=file(folder+"/tiles.bin",size_t(M)*TILE*2);
    double elapsed=seconds(t);
    printf("weights %zu %.6f %.3f\n",bytes.size(),elapsed,bytes.size()/1e9/elapsed);
    need(!memcmp(record.data()+15,digest(bytes).data(),64),"weights hash");
    auto w=device::alloc<S>(size_t(M)*TILE);
    auto c=device::alloc<Constants>(1);
    auto radii=device::alloc<W>(EMB*K);
    auto id=device::alloc<U>(8);
    GPU(cudaMemcpy(w,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(c,record.data()+tag,sizeof(Constants),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(radii,record.data()+rad,EMB*K*2,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(id,pin.data(),64,cudaMemcpyHostToDevice));
    auto mat=device::alloc<double>(size_t(M)*TILE);
    Model m{w,c,radii,mat,id};
    U* source=narrow?nullptr:device::alloc<U>(1<<30);
    if(narrow)model.build(30,w,s,size_t(M)*TILE);
    else model.build(30,source,s);
    widen<<<32768,256,0,s>>>(m,mat,source);
    model.commit(s);
    GPU(cudaStreamSynchronize(s));
    need(model.image.public_coefficients==32 &&
         !memcmp(record.data()+commit,device::download(model.image.public_payload,32).data(),256),
         "model root mismatch");
    return m;
}
Trace allocate(Shape h,Arena& a){
    return {a.get<W>(1024*h.m),a.get<B>(ST*h.m),a.get<int>(4*L*h.m),a.get<int>(F*h.m),
        a.get<int>(F*h.m),a.get<int>(F*h.m),a.get<int>(A*h.n*h.n),a.get<Dir>(ST*h.t),
        a.get<Head>(F*h.t*8),a.get<Row>(A*h.t),a.get<int>(1<<21),a.get<int>(1),
        a.get<int>(h.r*K),a.get<int>(h.r*K),a.get<int>(h.r),a.get<Edge>(EDGE),a.get<int>(1)};
}
size_t arena_bytes(Shape h){
    if(!h.thin||!h.rebuild)
        return std::max(size_t(12)<<30,2*size_t(PLANES)*h.m*sizeof(E)+size_t(7)*h.m*1024+(size_t(4)<<30));
    // Live integer planes, attention gaps, control buffers and margin
    // for CUB. Reserve only the largest of the disjoint workspaces.
    size_t live=(size_t(1)<<30)+size_t(3712)*h.m+sizeof(int)*A*h.n*h.n;
    size_t fields=std::max(PLANES*h.m,std::min(1024*h.m,1<<27));
    for(auto piece:pieces(h))fields=std::max(fields,size_t(6)*piece.n);
    return live+fields*sizeof(E);
}
struct Graphs {
    device::Capture lead,range,scores,lookup,moments,mat,trace,pack,next,send;
};
constexpr int PHASES=11,SUFFIX=8;
const char* names[PHASES]={"upload","lead","range","exact","lookup","moments","matrix",
                          "trace","openings","pack","return"};
int run(int argc,char** argv){
    need(argc>=10&&argc%2==0,
        "author MODEL_DIR REG PIN LIVE RESP KEEP [vectors-|pair-]single|split INPUT OUTPUT [INPUT OUTPUT ...]");
    auto t0=Clock::now();
    Shape h(std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));
    h.grid=!std::getenv("Q3_FIXED");
    h.narrow=!std::getenv("Q3_CANONICAL");
    h.compact=!std::getenv("Q3_DUPLICATE");
    h.fuse=!std::getenv("Q3_SEPARATE");
    h.rebuild=h.fuse&&!std::getenv("Q3_KEEP_PAIRS");
    h.thin=h.compact&&!std::getenv("Q3_MOMENT_PAIRS");
    std::string method_name=argv[7];
    bool paired=method_name.rfind("pair-",0)==0;
    h.vectors=paired||method_name.rfind("vectors-",0)==0;
    if(h.vectors)method_name.erase(0,paired?5:8);
    bool single=method_name=="single";
    need(single||method_name=="split","unknown bins");
    printf("shape %d %d %d %d %s\n",h.t,h.n,h.r,h.k,argv[7]);
    cudaStream_t s;
    GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto base=device::device_used();
    device::Stack model,trace,late;
    auto m=prepare(argv[1],argv[2],argv[3],model,s,h.narrow);
    if(h.narrow){
        trace.build(h.b+19,device::alloc<S>(size_t(PLANES)*h.m),s,size_t(PLANES)*h.m);
        late.build(26,device::alloc<S>(8*CELLS),s,8*CELLS);
    }else{
        trace.build(h.b+19,device::alloc<U>(size_t(512)*h.m),s);
        late.build(26,device::alloc<U>(1<<26),s);
    }
    device::Stack* groups[]={&late,&trace,&model};
    for(auto g:groups)need(g->image.public_coefficients==32,"commitment width");
    GPU(cudaStreamSynchronize(s));
    auto persistent=device::device_used()-base;
    Arena a(arena_bytes(h));
    auto ids=a.get<unsigned>(h.bytes()/4);
    auto mailbox=a.get<Mail>(1);
    Program p{h,m,allocate(h,a),s,a,ids,mailbox,a.get<B>(MAX_PUBLIC),a.get<E>(MAX_FIELDS),
              a.get<E>(6*1024*1024)};
    Blas blas(s,a.get<B>(32<<20));
    auto packet=a.get<B>(MAX_BYTES);
    B *host{},*mapped{},*request{};
    GPU(cudaHostAlloc(&host,MAX_BYTES+8,cudaHostAllocMapped));
    GPU(cudaHostGetDevicePointer(&mapped,host,0));
    GPU(cudaHostAlloc(&request,h.bytes(),cudaHostAllocDefault));
    auto status=reinterpret_cast<unsigned*>(host+MAX_BYTES);
    blas.product(1,16,16,16,false,m.mat,m.mat,reinterpret_cast<double*>(packet));
    GPU(cudaStreamSynchronize(s));
    printf("loaded %.6f %zu %zu\n",seconds(t0),persistent,a.capacity);
    auto t1=Clock::now();
    int method=prepare_counts();
    Graphs g;
    Query q[3]{};
    Forms f{};
    g.lead.build(s,[&]{
        GPU(cudaMemsetAsync(mailbox,0,sizeof(Mail),s));
        advice(p,blas,trace,method);
    });
    g.range.build(s,[&]{f.fixed=prescribed(p);f.r=ranges(p);});
    g.scores.build(s,[&]{f.e=exact(p,single);});
    g.lookup.build(s,[&]{f.a=make_test(p);f.o=lookup(p,f.a,late,single,q[0]);});
    auto lookup_peak=a.peak;
    g.moments.build(s,[&]{f.m=moments(p,f.o);});
    auto moment_peak=a.peak;
    g.mat.build(s,[&]{f.q=matrix(p,f.r,f.e,f.a,f.o,single,q[2]);});
    g.trace.build(s,[&]{q[1]=finish_trace(p,f,trace);bind_all(p,groups,q);});
    printf("watermarks %zu %zu %zu\n",lookup_peak,moment_peak,a.peak);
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
    printf("ready %.6f %zu %zu %d %d\n",seconds(t1),device::device_used()-base,a.peak,p.nf,p.nc);
    bool overlap=std::getenv("Q3_SERIAL")==nullptr;
    cudaStream_t side[2]{};
    cudaEvent_t done[2]{};
    if(overlap)for(int i=0;i<2;i++){
        GPU(cudaStreamCreateWithFlags(&side[i],cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming));
    }
    int failed=0;
    for(int step=8;step<argc;step+=2){
        auto input=file(argv[step],h.bytes());
        memcpy(request,input.data(),input.size());
        status[0]=0;status[1]=~0u;
        // No host decision, transfer of intermediate state or transcript
        // work until the GPU has returned all bytes and the final status.
        auto start=Clock::now();
        int idx=0;
        auto mark=[&](){GPU(cudaEventRecord(event[idx++],s));};
        mark();
        GPU(cudaMemcpyAsync(ids,request,h.bytes(),cudaMemcpyHostToDevice,s));
        mark();g.lead.run(s);mark();
        auto suffix=[&](){
            g.range.run(s);mark();g.scores.run(s);mark();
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
        auto ms=seconds(start)*1000;
        need(idx==phases+1,"event count");
        printf("replay %d %.6f %u %u %zu\n",(step-8)/2,ms,status[0],status[1],device::device_used()-base);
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
} // namespace q3

int main(int argc,char** argv) try {
    setbuf(stdout,nullptr);
    return q3::run(argc,argv);
} catch(const std::exception& e){
    fprintf(stderr,"author: %s\n",e.what());
    return 1;
}
