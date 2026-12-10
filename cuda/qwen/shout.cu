#include "shout.cuh"

namespace qwen_cuda {
namespace {

constexpr unsigned warp = 32;
constexpr unsigned warps = 4;
constexpr unsigned threads = warp * warps;
constexpr unsigned steps = 8;
constexpr size_t max_blocks = 4096;
constexpr size_t tile_rows = threads * steps;

__device__ Ext sum_peers(Ext value, unsigned peers, unsigned lane) {
    const unsigned rank = __popc(peers & ((1u << lane) - 1));
    const unsigned count = __popc(peers);
    for (unsigned step = 1; step < count; step *= 2) {
        const bool other = rank + step < count;
        const unsigned ordinal = other ? rank + step + 1 : rank + 1;
        unsigned from;
        asm("fns.b32 %0, %1, 0, %2;" : "=r"(from) : "r"(peers), "r"(ordinal));
        const Ext next{__shfl_sync(peers, value.c0, from), __shfl_sync(peers, value.c1, from)};
        if (other) value = value + next;
    }
    return value;
}

__global__ void bucket(const uint8_t* keys, const Ext* weights, size_t rows,
                       LaneSums* partial, LaneSums* sums, unsigned* invalid) {
    __shared__ LaneSums local[warps];
    const unsigned lane = threadIdx.x % warp;
    const unsigned worker = threadIdx.x / warp;
    if (lane < shout_lanes) local[worker].lane[lane] = zero;
    __syncwarp();

    for (size_t base = size_t(blockIdx.x) * tile_rows;
         base < rows; base += size_t(gridDim.x) * tile_rows) {
        const size_t live = rows - base;
        for (unsigned step = 0; step < steps; ++step) {
            const unsigned offset = step * threads + threadIdx.x;
            const bool active = offset < live;
            const uint8_t key = active ? keys[base + offset] : absent;
            if (key >= shout_lanes && key != absent) atomicOr(invalid, 1u);
            const unsigned label = key < shout_lanes ? key : shout_lanes;
            const unsigned peers = __match_any_sync(0xffffffffu, label);
            if (label < shout_lanes) {
                const Ext folded = sum_peers(weights[base + offset], peers, lane);
                if ((peers & ((1u << lane) - 1)) == 0) {
                    local[worker].lane[label] = local[worker].lane[label] + folded;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();
    if (threadIdx.x < shout_lanes) {
        Ext sum{};
        for (unsigned w = 0; w < warps; ++w) sum = sum + local[w].lane[lane];
        if (gridDim.x == 1) sums->lane[lane] = sum;
        else partial[blockIdx.x].lane[lane] = sum;
    }
}

__global__ void merge(const LaneSums* partial, size_t blocks, LaneSums* sums) {
    // Each warp sums one bin. The last dimension is padded to one warp.
    const unsigned lane = threadIdx.x;
    Ext result{};
    for (size_t i = lane; i < blocks; i += warp) result = result + partial[i].lane[blockIdx.x];
    for (unsigned step = warp / 2; step != 0; step /= 2) {
        result = result + Ext{__shfl_down_sync(0xffffffffu, result.c0, step),
                              __shfl_down_sync(0xffffffffu, result.c1, step)};
    }
    if (lane == 0) sums->lane[blockIdx.x] = result;
}

} // namespace

size_t shout_scratch(size_t rows) {
    const size_t blocks = rows / tile_rows + (rows % tile_rows != 0);
    return blocks < max_blocks ? blocks : max_blocks;
}

cudaError_t record_lane_sums(const uint8_t* keys, const Ext* weights, size_t rows,
                             LaneSums* scratch, LaneSums* sums, unsigned* invalid,
                             cudaStream_t stream) {
    if (!sums || !invalid) return cudaErrorInvalidValue;
    if (!rows) return cudaMemsetAsync(sums, 0, sizeof(LaneSums), stream);
    const auto blocks = static_cast<unsigned>(shout_scratch(rows));
    if (!keys || !weights || (blocks > 1 && !scratch)) return cudaErrorInvalidValue;
    bucket<<<blocks, threads, 0, stream>>>(keys, weights, rows, scratch, sums, invalid);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess || blocks == 1) return status;
    merge<<<shout_lanes, warp, 0, stream>>>(scratch, blocks, sums);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
