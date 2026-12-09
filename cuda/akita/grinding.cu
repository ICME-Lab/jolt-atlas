#include "duplex.cuh"
#include "opening_kernels.cuh"
#include "workspace.cuh"

#include <cuda/atomic>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128;

__global__ void start(const Duplex* input, GrindWork* work, const unsigned* success) {
    if (!*success) return;
    const unsigned i = threadIdx.x;
    if (i < 25) work->transcript.words[i] = input->words[i];
    if (i == 0) {
        work->transcript.absorb = input->absorb;
        work->transcript.squeeze = input->squeeze;
        work->best = UINT64_MAX;
        work->found = 0;
    }
}

__device__ DuplexWarp candidate(DuplexWarp transcript, uint64_t nonce) {
    transcript.absorb_words(nonce, 1);
    transcript.word = keccak(transcript.word, threadIdx.x % 32);
    transcript.absorb_at = 0;
    transcript.squeeze_at = 1;
    return transcript;
}

// For small targets a single block tests a consecutive batch per iteration.
// The winning warp already holds the transcript after the smallest nonce.
__global__ void search_small(Duplex* state, uint64_t end, uint64_t mask,
                             uint64_t* nonce, unsigned* success) {
    if (!*success) return;
    constexpr unsigned warps = threads / 32;
    __shared__ unsigned hits[warps], winner;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    DuplexWarp initial(*state);
    if (initial.absorb_at == 17) {
        initial.word = keccak(initial.word, lane);
        initial.absorb_at = 0;
    }
    for (uint64_t base = 0; base <= end; base += warps) {
        const auto trial = candidate(initial, base + warp);
        const bool match = (lane_word(trial.word, 0) & mask) == 0;
        if (lane == 0) hits[warp] = match;
        __syncthreads();
        if (threadIdx.x == 0) {
            winner = 0;
            while (winner < warps && !hits[winner]) ++winner;
        }
        __syncthreads();
        if (winner < warps) {
            if (warp == winner) {
                trial.store(*state);
                if (lane == 0) *nonce = base + warp;
            }
            return;
        }
    }
    if (threadIdx.x == 0) {
        *nonce = UINT64_MAX;
        *success = 0;
    }
}

__global__ void search(GrindWork* work, uint64_t end, uint64_t mask, const unsigned* success) {
    if (!*success) return;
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

__global__ void finish(GrindWork* work, Duplex* output, uint64_t* nonce, unsigned* success) {
    if (!*success) return;
    if (work->found) candidate(DuplexWarp(work->transcript), work->best).store(*output);
    if (threadIdx.x == 0) {
        *nonce = work->best;
        if (!work->found) *success = 0;
    }
}

}  // namespace

cudaError_t record_grind(Duplex* transcript, unsigned bits, unsigned blocks, GrindWork* work,
                         uint64_t* nonce, unsigned* success, cudaStream_t stream) {
    if (!bits) return cudaSuccess;
    const uint64_t end = UINT64_MAX >> (57 - bits);
    const uint64_t mask = (uint64_t{1} << bits) - 1;
    if (bits <= single_block_grind_bits) {
        search_small<<<1, threads, 0, stream>>>(transcript, end, mask, nonce, success);
        return cudaGetLastError();
    }
    start<<<1, 32, 0, stream>>>(transcript, work, success);
    search<<<blocks, threads, 0, stream>>>(work, end, mask, success);
    finish<<<1, 32, 0, stream>>>(work, transcript, nonce, success);
    return cudaGetLastError();
}

}  // namespace akita_cuda
