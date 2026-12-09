#pragma once

#include "fp64.cuh"

namespace akita_cuda {

__device__ inline void encode_extension(uint8_t* out, Ext value) {
    for (unsigned byte = 0; byte < 8; ++byte) {
        out[byte] = uint8_t(value.c0 >> (8 * byte));
        out[byte + 8] = uint8_t(value.c1 >> (8 * byte));
    }
}

// Proof nonces use canonical unsigned LEB128, unlike the fixed-width
// word absorbed by the transcript.
__device__ inline unsigned encode_nonce(uint8_t* proof, unsigned offset, uint64_t nonce) {
    do {
        const uint8_t byte = uint8_t(nonce & 127);
        nonce >>= 7;
        if (threadIdx.x == 0) proof[offset] = byte | (nonce ? 128 : 0);
        ++offset;
    } while (nonce);
    return offset;
}

}  // namespace akita_cuda
