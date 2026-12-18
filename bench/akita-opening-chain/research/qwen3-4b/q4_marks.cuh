#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>

void q4_time(unsigned, bool, cudaStream_t);
cudaError_t q4_graph_time(unsigned, bool, cudaGraph_t, cudaGraphNode_t&);
cudaError_t q4_report(bool);
inline bool q4_measure() { return std::getenv("Q4_NATIVE") != nullptr; }
inline unsigned q4_bucket(unsigned n) { return n == 4096 ? 2 : n == 1024 ? 1 : 0; }
struct Q4Timer {
    int slot;
    cudaStream_t stream;
    Q4Timer(int n, cudaStream_t s):slot(q4_measure() ? n : -1),stream(s) {
        if (slot >= 0) q4_time(slot, false, stream);
    }
    ~Q4Timer() { if (slot >= 0) q4_time(slot, true, stream); }
};
