#pragma once

#include "kernels.cuh"

namespace bitz_cuda {

// BLAKE3 compression and tree operations on canonical little-endian records.
struct BlakeCv {
    uint32_t word[8];
};
static __device__ __constant__ uint32_t blake_iv[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
};
static __device__ __constant__ unsigned blake_schedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

enum BlakeFlag : uint32_t {
    chunk_start = 1,
    chunk_end = 2,
    parent = 4,
    root = 8,
    derive_context = 32,
    derive_material = 64,
};

__device__ __forceinline__ uint32_t blake_rotate(uint32_t x, unsigned s) {
    return __funnelshift_r(x, x, s);
}

__device__ __forceinline__ void blake_g(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t x,
                                        uint32_t y) {
    a += b + x;
    d = blake_rotate(d ^ a, 16);
    c += d;
    b = blake_rotate(b ^ c, 12);
    a += b + y;
    d = blake_rotate(d ^ a, 8);
    c += d;
    b = blake_rotate(b ^ c, 7);
}

__device__ __forceinline__ BlakeCv blake_compress(BlakeCv cv, const uint32_t *m, Index counter,
                                                  uint32_t bytes, uint32_t flags) {
    uint32_t v[16];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        v[i] = cv.word[i];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        v[8 + i] = blake_iv[i];
    v[12] = uint32_t(counter);
    v[13] = uint32_t(counter >> 32);
    v[14] = bytes;
    v[15] = flags;
#pragma unroll
    for (unsigned r = 0; r < 7; ++r) {
        const auto *s = blake_schedule[r];
        blake_g(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        blake_g(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        blake_g(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        blake_g(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        blake_g(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        blake_g(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        blake_g(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        blake_g(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        cv.word[i] = v[i] ^ v[8 + i];
    return cv;
}

__device__ __forceinline__ BlakeCv blake_iv_cv() {
    BlakeCv iv{};
    for (unsigned i = 0; i < 8; ++i)
        iv.word[i] = blake_iv[i];
    return iv;
}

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

__device__ __forceinline__ BlakeCv blake_parent_cv(const BlakeCv& left, const BlakeCv& right,
                                                   BlakeCv key, uint32_t flags) {
    uint32_t message[16];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        message[i] = left.word[i];
        message[8 + i] = right.word[i];
    }
    return blake_compress(key, message, 0, 64, parent | flags);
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
