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

// The canonical profile is byte-aligned, not necessarily word-aligned.
__device__ inline uint64_t commitment_digest_lane(const uint8_t* prefix, unsigned prefix_bytes,
                                                  const uint64_t* fields, size_t count) {
    const unsigned lane = threadIdx.x;
    const size_t length = prefix_bytes + count * 8;
    uint64_t state = 0;
    for (size_t begin = 0; begin <= length; begin += 136) {
        uint64_t word = 0;
        if (lane < 17) {
            #pragma unroll
            for (unsigned byte = 0; byte < 8; ++byte) {
                const size_t offset = begin + 8 * lane + byte;
                if (offset < prefix_bytes) word |= uint64_t(prefix[offset]) << (8 * byte);
                else if (offset < length) {
                    const size_t field_byte = offset - prefix_bytes;
                    const uint64_t value = fields[field_byte / 8] >> (8 * (field_byte % 8));
                    word |= (value & 255) << (8 * byte);
                } else if (offset == length) word |= uint64_t{6} << (8 * byte);
            }
            if (begin + 136 > length && lane == 16) word ^= uint64_t{1} << 63;
        }
        state = keccak(state ^ word, lane);
    }
    return state;
}

} // namespace akita_cuda
