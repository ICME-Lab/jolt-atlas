#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace akita_cuda {

struct FoldPrefixTiming {
    uint64_t begin, first, second, third;
};

struct RecursiveFoldTiming {
    uint64_t witness, commitment, challenges, binding;
    FoldPrefixTiming prefix;
};

struct OpeningLevelTiming {
    uint64_t begin, preparation, commitment, payload, search;
    RecursiveFoldTiming fold;
    uint64_t end;
};

struct OpeningTailTiming {
    uint64_t begin, rows, search, response, wire;
};

#ifdef __CUDACC__
static __global__ void stamp_opening_time(uint64_t* timestamp) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *timestamp = now;
}

static inline void record_opening_time(cudaError_t& status, cudaStream_t stream,
                                        uint64_t* timestamp) {
    if (status != cudaSuccess || !timestamp) return;
    stamp_opening_time<<<1, 1, 0, stream>>>(timestamp);
    status = cudaGetLastError();
}

// Kernel nodes also work inside CUDA conditional graphs.
static inline void mark_opening_time(cudaError_t& status, cudaGraph_t graph,
                              cudaGraphNode_t& previous, uint64_t* timestamp) {
    if (status != cudaSuccess || !timestamp) return;
    cudaGraphNode_t next{};
    void* args[] = {&timestamp};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(stamp_opening_time);
    params.gridDim = params.blockDim = 1;
    params.kernelParams = args;
    status = cudaGraphAddKernelNode(&next, graph, previous ? &previous : nullptr,
                                    previous ? 1 : 0, &params);
    if (status == cudaSuccess) previous = next;
}
#endif

} // namespace akita_cuda
