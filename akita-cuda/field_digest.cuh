#pragma once

#include "duplex.cuh"

namespace akita_cuda {

// DigestHasher under Akita's default transcript-keccak feature is SHA3-256.
// The proof sponge itself remains the ordinary Keccak overwrite duplex.
__device__ inline uint64_t field_digest_lane(const uint64_t* fields, unsigned count) {
    constexpr char tag[32] = "akita-pcs/field-digest/v8";
    const unsigned lane = threadIdx.x;
    uint64_t tag_word = 0;
    if (lane < 4) {
        for (unsigned byte = 0; byte < 8; ++byte)
            tag_word |= uint64_t(uint8_t(tag[lane * 8 + byte])) << (byte * 8);
    }
    uint64_t state = 0;
    for (size_t begin = 0; begin <= size_t(count) + 4; begin += 17) {
        const size_t i = begin + lane;
        uint64_t word = 0;
        if (lane < 17) {
            if (i < 4) word = tag_word;
            else if (i < size_t(count) + 4) word = fields[i - 4];
            if (begin + 17 > size_t(count) + 4) {
                if (i == size_t(count) + 4) word ^= 0x06;
                if (lane == 16) word ^= uint64_t{1} << 63;
            }
        }
        state = keccak(state ^ word, lane);
    }
    return state;
}

} // namespace akita_cuda
