#include "duplex.cuh"
#include "workspace.cuh"

#include <cuda/atomic>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128;

struct Work {
    Duplex transcript;
    Duplex result;
    unsigned long long best;
    unsigned found;
};

__device__ DuplexWarp candidate(DuplexWarp transcript, uint64_t nonce) {
    transcript.absorb_words(nonce, 1);
    transcript.word = keccak(transcript.word, threadIdx.x % 32);
    transcript.absorb_at = 0;
    transcript.squeeze_at = 1;
    return transcript;
}

__global__ void search(Work* work, uint64_t end, uint64_t mask) {
    DuplexWarp initial(work->transcript);
    const unsigned lane = threadIdx.x % 32;
    // Deal with a full absorbing block once per warp, before testing nonces.
    if (initial.absorb_at == 17) {
        initial.word = keccak(initial.word, lane);
        initial.absorb_at = 0;
    }
    const uint64_t stride = uint64_t(gridDim.x) * (blockDim.x / 32);
    uint64_t nonce = uint64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> best(work->best);
    uint64_t observed = UINT64_MAX;
    for (unsigned iteration = 0; nonce <= end; ++iteration) {
        if (iteration % 16 == 0) {
            const uint64_t bound = lane == 0 ? best.load(cuda::memory_order_relaxed) : 0;
            observed = lane_word(bound, 0);
        }
        if (nonce > observed) return;
        const auto transcript = candidate(initial, nonce);
        if ((lane_word(transcript.word, 0) & mask) == 0) {
            if (lane == 0) {
                atomicMin(&work->best, nonce);
                atomicExch(&work->found, 1u);
            }
            return;
        }
        if (end - nonce < stride) return;
        nonce += stride;
    }
}

__global__ void finish(Work* work) {
    if (work->found) candidate(DuplexWarp(work->transcript), work->best).store(work->result);
}

}  // namespace

extern "C" unsigned akita_cuda_grind(const Duplex* input, unsigned bits,
                                    uint64_t* nonce, Duplex* result) {
    if (!input || !nonce || !result || bits == 0 || bits > 57 ||
        input->absorb > 17 || input->squeeze > 17) return cudaErrorInvalidValue;
    int device, sms;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    void* memory = nullptr;
    if (status == cudaSuccess) status = scratch_allocate(&memory, sizeof(Work));
    if (status != cudaSuccess) return status;
    Work host{*input, {}, ~0ull, 0};
    auto* work = static_cast<Work*>(memory);
    status = cudaMemcpy(work, &host, sizeof(host), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        search<<<4 * sms, threads>>>(work, UINT64_MAX >> (57 - bits), (uint64_t{1} << bits) - 1);
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            finish<<<1, 32>>>(work);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess) status = cudaMemcpy(&host, work, sizeof(host), cudaMemcpyDeviceToHost);
        else cudaStreamSynchronize(nullptr);
    }
    scratch_release(memory);
    if (status != cudaSuccess) return status;
    if (!host.found) return cudaErrorInvalidValue;
    *nonce = host.best;
    *result = host.result;
    return cudaSuccess;
}

}  // namespace akita_cuda
