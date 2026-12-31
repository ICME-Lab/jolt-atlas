// Full signed range in each low slice. The extension of each XOR bit is
// a+b-2ab because its two variables are distinct.
#include "stack.cuh"
using namespace device;
__global__ void fill_source(uint64_t* data, unsigned size) {
    for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<size;i+=gridDim.x*blockDim.x)
        data[i]=signed_digit(int((i^(i>>16))&65535)-32768).c0;
}
__global__ void statement(Ext* point, uint64_t* binding, unsigned bits, const unsigned* seed) {
    if (threadIdx.x) return;
    for (unsigned i=0;i<4;i++) binding[i]=(*seed+i)*UINT64_C(0x8166ad775763b7f);
    for (unsigned i=0;i<bits;i++) point[i]={*seed+2*i,*seed*7+3*i};
    Ext v=signed_digit(-32768);
    for (unsigned i=0;i<16;i++) {
        const Ext a=point[i], b=16+i<bits ? point[16+i] : Ext{};
        v = v + signed_digit(1<<i)*(a+b-signed_digit(2)*a*b);
    }
    point[bits]=v;
}
int main(int argc, char** argv) try {
    need(argc==2,"fixture BITS");
    const unsigned n=unsigned(std::stoul(argv[1]));
    need(n>=23 && n<=30,"bits");
    cudaStream_t s;
    GPU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    const size_t start=device_used();
    const auto t0=steady_clock::now();
    uint64_t* values=alloc<uint64_t>(1u<<n);
    auto seed=alloc<unsigned>(1);
    Stack a;
    a.build(n,values,s);
    GPU(cudaStreamSynchronize(s));
    Capture first,claims;
    first.build(s,[&](){
        fill_source<<<8192,256,0,s>>>(values,1u<<n);
        a.commit(s);
    });
    claims.build(s,[&](){statement<<<1,1,0,s>>>(a.point,a.binding,n,seed);});
    cudaEvent_t t[3];
    for (auto& e:t) GPU(cudaEventCreate(&e));
    const auto ready=duration<double>(steady_clock::now()-t0).count();
    const size_t used=device_used()-start;
    printf("prepared %u %.4f %zu %zu\n",n,ready,used,opening_capacity(a.graph));
    for (unsigned k=0;k<3;++k) {
        const unsigned input=31+3*k;
        GPU(cudaMemcpyAsync(seed,&input,4,cudaMemcpyHostToDevice,s));
        GPU(cudaEventRecord(t[0],s));
        first.run(s);
        GPU(cudaEventRecord(t[1],s));
        claims.run(s);
        a.open(s);
        GPU(cudaEventRecord(t[2],s));
        GPU(cudaStreamSynchronize(s));
        auto result=download(opening_records(a.graph),1).front();
        if (!result.success || !result.size || result.size>opening_capacity(a.graph)) {
            a.diagnose();
            throw std::runtime_error("incomplete opening");
        }
        float commit,open;
        GPU(cudaEventElapsedTime(&commit,t[0],t[1]));
        GPU(cudaEventElapsedTime(&open,t[1],t[2]));
        printf("run %u %u %.5f %.5f %zu %zu\n",n,k,commit,open,result.size,a.image.public_coefficients*8);
        std::ofstream f("results/"+std::to_string(n)+"-"+std::to_string(k)+".opening",std::ios::binary);
        write(f,download(a.binding,4));
        write(f,download(a.image.public_payload,a.image.public_coefficients));
        write(f,download(a.point,n+1));
        write(f,download(opening_bytes(a.graph),result.size));
    }
    for (auto e:t) GPU(cudaEventDestroy(e));
    GPU(cudaFree(seed)); GPU(cudaFree(values));
    GPU(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
