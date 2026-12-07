#pragma once

#include "gkr.cuh"

namespace bitz_cuda {

// One warp owns the SHAKE state, and one lane owns each Keccak word.
// Keep the absorbing state separate from the reader as in Spongefish's SHAKE XOF.
static __device__ __constant__ u64 round_constant[24] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull,
    0x8000000080008000ull, 0x000000000000808bull, 0x0000000080000001ull,
    0x8000000080008081ull, 0x8000000000008009ull, 0x000000000000008aull,
    0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull,
    0x8000000000008003ull, 0x8000000000008002ull, 0x8000000000000080ull,
    0x000000000000800aull, 0x800000008000000aull, 0x8000000080008081ull,
    0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull,
};
static __device__ __constant__ unsigned rotation[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21,
    8, 18, 2, 61, 56, 14,
};

__device__ __forceinline__ u64 lane_word(u64 v, unsigned source) {
    return __shfl_sync(0xffffffffu, v, int(source));
}

__device__ __forceinline__ u64 keccak(u64 v, unsigned lane) {
    const unsigned x = lane % 5, y = lane < 25 ? lane / 5 : 0;
    // Five lanes per Keccak column. The unused lanes form a separate group.
    const unsigned column = lane < 25 ? 0x00108421u << x : 0xfe000000u;
    const unsigned source = (x + 3 * y) % 5 + 5 * x;
    const unsigned rot = rotation[source];
    for (unsigned i = 0; i < 24; ++i) {
        const u64 lo = __reduce_xor_sync(column, uint32_t(v));
        const u64 hi = __reduce_xor_sync(column, uint32_t(v >> 32));
        const u64 parity = lo | (hi << 32);
        const u64 c = lane_word(parity, (x + 1) % 5);
        const u64 theta = v ^ lane_word(parity, (x + 4) % 5) ^ ((c << 1) | (c >> 63));
        const u64 p = lane_word(theta, source);
        const u64 b = rot ? (p << rot) | (p >> (64 - rot)) : p;
        const u64 b1 = lane_word(b, (x + 1) % 5 + 5 * y);
        const u64 b2 = lane_word(b, (x + 2) % 5 + 5 * y);
        v = b ^ (~b1 & b2) ^ (lane == 0 ? round_constant[i] : 0);
    }
    return v;
}

struct ShakeLane {
    u64 absorbing, reader;
    unsigned offset, read, lane;

    __device__ ShakeLane() = default;
    __device__ explicit ShakeLane(const ShakeState& state)
        : reader(0), offset(state.offset), read(0), lane(threadIdx.x & 31) {
        absorbing = lane < 25 ? state.absorbing[lane] : 0;
    }

    // GKR kernels absorb a record before sampling. Only the state that survives
    // that absorption is needed until the stage hands the transcript off.
    __device__ void save_absorbing(ShakeState& state) const {
        if (lane < 25) state.absorbing[lane] = absorbing;
        if (lane == 0) state.offset = offset;
    }

    __device__ void save(ShakeState& state) const {
        save_absorbing(state);
        if (lane < 25) state.reader[lane] = reader;
        if (lane == 0) state.read = read;
    }

    __device__ void absorb_bytes(const uint8_t* input, uint64_t size) {
        read = 0;
        while (size) {
            const unsigned room = 168 - offset;
            const unsigned take = size < room ? unsigned(size) : room;
            if (lane < 21) {
                const unsigned start = lane * 8;
                if (offset == 0 && take == 168) {
                    const auto* word = input + start;
                    u64 value;
                    // A full block can follow a partial input span.
                    if ((reinterpret_cast<uintptr_t>(word) & 7) == 0) {
                        __builtin_memcpy(&value, word, sizeof(value));
                    } else {
                        value = 0;
                        #pragma unroll
                        for (unsigned i = 0; i < 8; ++i) value |= u64(word[i]) << (8 * i);
                    }
                    absorbing ^= value;
                } else {
                    u64 value = 0;
                    #pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        const unsigned pos = start + i;
                        if (pos >= offset && pos < offset + take)
                            value |= u64(input[pos - offset]) << (8 * i);
                    }
                    absorbing ^= value;
                }
            }
            offset += take;
            if (offset == 168) {
                absorbing = keccak(absorbing, lane);
                offset = 0;
            }
            input += take;
            size -= take;
        }
    }

    // Column records start at an aligned address. If the preceding transcript
    // leaves a partial rate block, combine aligned words in the bulk loop.
    __device__ void absorb_aligned_bytes(const uint8_t* input, uint64_t size) {
        if (!offset || size <= 168 - offset) {
            absorb_bytes(input, size);
            return;
        }
        const unsigned prefix = 168 - offset;
        absorb_bytes(input, prefix);
        const unsigned skew = prefix & 7;
        if (!skew) {
            absorb_bytes(input + prefix, size - prefix);
            return;
        }
        const auto* aligned = reinterpret_cast<const u64*>(input + prefix - skew);
        uint64_t remaining = size - prefix;
        const unsigned shift = skew * 8;
        while (remaining >= 168 + 8 - skew) {
            if (lane < 21)
                absorbing ^= (aligned[lane] >> shift) | (aligned[lane + 1] << (64 - shift));
            absorbing = keccak(absorbing, lane);
            aligned += 21;
            remaining -= 168;
        }
        absorb_bytes(reinterpret_cast<const uint8_t*>(aligned) + skew, remaining);
    }

    // Records are whole words, but statement encoding can leave an unaligned
    // absorbing offset. Split each word at the lane or rate boundary.
    __device__ void absorb(F128 a, F128 b) {
        read = 0;
        const u64 words[4] = {a.lo, a.hi, b.lo, b.hi};
        for (u64 word : words) {
            const unsigned shift = 8 * (offset % 8);
            const unsigned index = offset / 8;
            if (lane == index) absorbing ^= word << shift;
            if (offset + 8 >= 168) {
                absorbing = keccak(absorbing, lane);
                offset = offset + 8 - 168;
                if (shift && lane == 0) absorbing ^= word >> (64 - shift);
            } else {
                offset += 8;
                if (shift && lane == index + 1) absorbing ^= word >> (64 - shift);
            }
        }
    }

    __device__ u64 sample_word() {
        if (read == 0) {
            reader = absorbing ^ (lane == offset / 8 ? 0x1full << (8 * (offset % 8)) : 0)
                     ^ (lane == 20 ? 0x8000000000000000ull : 0);
            reader = keccak(reader, lane);
        } else if (read % 168 == 0) {
            reader = keccak(reader, lane);
        }
        const u64 word = lane_word(reader, (read % 168) / 8);
        read += 8;
        return word;
    }

    __device__ F128 sample() {
        const u64 low = sample_word(), high = sample_word();
        return {low, high};
    }
};

} // namespace bitz_cuda
