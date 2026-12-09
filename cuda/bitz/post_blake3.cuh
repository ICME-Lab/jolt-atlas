#pragma once

#include "kernels.cuh"

#include "blake3.cuh"

namespace bitz_cuda {

template <typename Record>
__device__ __forceinline__ BlakeCv blake_full_chunk(const Record* entries, Index index,
                                                     BlakeCv cv, uint32_t mode) {
    for (unsigned block = 0; block < 16; ++block) {
        uint32_t message[16];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const auto value = entries[block * 4 + j];
            message[4 * j] = uint32_t(value.lo);
            message[4 * j + 1] = uint32_t(value.lo >> 32);
            message[4 * j + 2] = uint32_t(value.hi);
            message[4 * j + 3] = uint32_t(value.hi >> 32);
        }
        uint32_t flags = mode;
        if (block == 0) flags |= chunk_start;
        if (block == 15) flags |= chunk_end;
        cv = blake_compress(cv, message, index, 64, flags);
    }
    return cv;
}

__global__ void post_blake_key(BlakeCv *key) {
    constexpr char context[] = "bitz/pcs/bit-inner-product-weights/v1";
    uint32_t message[16]{};
    for (unsigned i = 0; i < sizeof(context) - 1; ++i)
        message[i / 4] |= uint32_t(context[i]) << (8 * (i % 4));
    *key = blake_compress(blake_iv_cv(), message, 0, sizeof(context) - 1,
                          derive_context | chunk_start | chunk_end | root);
}

__global__ void post_blake_chunks(const F128 *rows, const F128 *cols, Index row_chunks, Index count,
                                  const BlakeCv *key, BlakeCv *out) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const F128 *entries = i < row_chunks ? rows + i * 64 : cols + (i - row_chunks) * 64;
    out[i] = blake_full_chunk(entries, i, *key, derive_material);
}

__global__ void post_blake_parents(const BlakeCv *in, Index count, const BlakeCv *key, BlakeCv *out, PostTiming *timing) {
    const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (2 * i >= count)
        return;
    if (2 * i + 1 == count) {
        out[i] = in[2 * i];
        return;
    }
    const uint32_t flags = derive_material | (count == 2 ? root : 0);
    out[i] = blake_parent_cv(in[2 * i], in[2 * i + 1], *key, flags);
    if (timing && count == 2) timing->digest_done_ns = diagnostic_stamp(true);
}

} // namespace bitz_cuda
