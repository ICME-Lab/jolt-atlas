#pragma once
#include "dense_opening.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace device {
using namespace akita_cuda;
using namespace std::chrono;
inline void need(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
inline void cuda(cudaError_t status, const char* expr, int line) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(expr) + " @" +
        std::to_string(line) + " " + cudaGetErrorString(status));
}
#define GPU(e) device::cuda((e), #e, __LINE__)
template <typename T> T* alloc(size_t n) {
    T* ptr{};
    GPU(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}
template <typename T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    GPU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class T> T* upload(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <typename T> std::vector<T> read(std::istream& f, size_t n) {
    std::vector<T> data(n);
    need(bool(f.read(reinterpret_cast<char*>(data.data()), n*sizeof(T))), "short file");
    return data;
}
template <typename T> void write(std::ostream& f, const std::vector<T>& v) {
    need(bool(f.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(T))), "write failed");
}
inline size_t device_used() {
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    return total - free;
}
struct Capture {
    cudaGraphExec_t exec{};
    template<class Fn> void build(cudaStream_t s, Fn fn) {
        cudaGraph_t g{};
        GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        fn();
        GPU(cudaStreamEndCapture(s, &g));
        GPU(cudaGraphInstantiate(&exec, g, 0));
        GPU(cudaGraphDestroy(g));
    }
    void run(cudaStream_t s) const { GPU(cudaGraphLaunch(exec,s)); }
    ~Capture() { if (exec) cudaGraphExecDestroy(exec); }
};

struct Stack {
    unsigned n{};
    OpeningLayout layout{};
    uint64_t *setup{}, *preamble{}, *binding{};
    void* source{};
    size_t signed_words{};
    Ext* point{};
    CommitmentPlan* root{};
    CommitmentView image{};
    OpeningPlan* plan{};
    const AkitaOpeningPlan* graph{};
    std::vector<uint8_t> prefix;
    std::vector<uint64_t> header;
    void build(unsigned bits, void* values, cudaStream_t s, size_t words=0) {
        n = bits;
        const auto stem = std::to_string(bits);
        std::ifstream desc(stem+".layout"), f(stem+".setup", std::ios::binary);
        need(desc && read_opening_layout(desc, layout) && layout.variables == n, "opening layout");
        auto h = read<uint64_t>(f,7);
        need(!memcmp(h.data(),"Q3STACK1",8) && h[1]==n && h[2]<(1ull<<29) &&
             h[3]<(1<<20) && !(h[3]%8) && h[4]+32<=h[3] && !(h[4]%8)
             && h[5]<(1<<20), "setup parameters");
        setup = upload(read<uint64_t>(f,h[2]));
        header = read<uint64_t>(f,h[3]/8);
        preamble = upload(header);
        binding = preamble + h[4]/8;
        prefix = read<uint8_t>(f,h[5]);
        need(f.peek()==EOF, "setup trailing data");
        point = alloc<Ext>(n+1);
        source = values;
        signed_words = words;
        GPU(prepare_root_commitment(&root,layout,setup,h[2],s));
        image = commitment_view(root);
        need(image.public_coefficients*8==h[6], "unexpected image");
        OpeningInput in{setup,h[2],image,source,point,point+n,header.data(),unsigned(header.size()),
                        false,nullptr,prefix.data(),unsigned(prefix.size()),preamble,signed_words};
        GPU(build_opening(&plan,layout,in,s));
        graph = opening_graph(plan);
    }
    void commit(cudaStream_t s) const { GPU(record_commitment(root,source,size_t(1)<<n,s,nullptr,signed_words)); }
    void open(cudaStream_t s) const { GPU(launch_opening_graph(graph,s)); }
    void diagnose() const {
        for (unsigned i=0;i<layout.levels.size();i++) {
            OpeningLevelStatus x{};
            GPU(read_opening_level_status(graph,i,x));
            fprintf(stderr,"level %u payload %u search %u binding %u stages %u %u %u trials %u\n",
                    i,x.payload,x.fold_search,x.binding,x.stage1,x.stage2,x.stage3,x.fold_trials);
        }
    }
    ~Stack() {
        if (plan) free_opening(plan);
        if (root) free_commitment(root);
        cudaFree(setup); cudaFree(preamble); cudaFree(point);
    }
};
} // namespace device
