#pragma once
#include "core.cuh"

extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);

namespace q4 {
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point a){
    return std::chrono::duration<double,std::milli>(Clock::now()-a).count();
}
inline std::string sha(const void* b,size_t n){
    B sum[32];
    need(SHA256(static_cast<const B*>(b),n,sum)!=nullptr,"digest");
    std::string out;
    for(B x:sum){
        char buf[3];
        snprintf(buf,sizeof buf,"%02x",int(x));
        out+=buf;
    }
    return out;
}
constexpr char PIN[]="7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153";
G void activate_table(const Constants* c,S* values){
    for(int i=gid();i<=(32<<18);i+=stride()){
        int lo=0,hi=4769;
        while(hi>lo+1){
            int mid=(lo+hi)/2;
            if(c->label[mid].start<=i-(16<<18))lo=mid;else hi=mid;
        }
        values[i]=S(c->label[lo].high);
    }
}
inline Model prepare(const char* file,const char* weight,cudaStream_t s,device::Stack& g){
    auto start=Clock::now();
    std::ifstream f(file,std::ios::binary),w(weight,std::ios::binary);
    auto r=device::read<B>(f,48+sizeof(Constants)+256);
    need(f.peek()==EOF&&sha(r.data(),r.size())==PIN,"registration");
    Constants* c=device::alloc<Constants>(1);
    GPU(cudaMemcpy(c,r.data()+48,sizeof(*c),cudaMemcpyHostToDevice));
    U* pin=device::alloc<U>(4);
    B digest[32];
    SHA256(r.data(),r.size(),digest);
    GPU(cudaMemcpy(pin,digest,32,cudaMemcpyHostToDevice));
    S* labels=device::alloc<S>((32<<18)+1);
    auto source=device::alloc<S>(1ull<<32);
    {
        std::vector<S> buf(1<<24);
        for(unsigned i=0;i<256;i++){
            need(bool(w.read(reinterpret_cast<char*>(buf.data()),1<<25)),"signed source");
            GPU(cudaMemcpy(source+(size_t(i)<<24),buf.data(),1<<25,cudaMemcpyHostToDevice));
        }
        need(w.peek()==EOF,"source padding");
    }
    printf("weight_ms %.3f\n",elapsed(start));fflush(stdout);
    activate_table<<<32768,256,0,s>>>(c,labels);
    {
        g.build(32,source,s,1ull<<32);
        g.commit(s);
        GPU(cudaStreamSynchronize(s));
        need(g.image.public_coefficients==32&&!memcmp(device::download(g.image.public_payload,32).data(),
            r.data()+48+sizeof(Constants),256),"weight root");
        printf("root 32 %zu %.3f\n",device::device_used(),elapsed(start));fflush(stdout);
    }
    return {source,c,labels,pin};
}
} // namespace q4
