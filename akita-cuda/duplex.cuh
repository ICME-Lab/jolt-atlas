#pragma once

#include "sumcheck.cuh"

namespace akita_cuda {

// Warp Keccak permutation adapted from world-bitz-cuda/shake.cuh.
// Akita uses Spongefish's overwrite duplex with a 136-byte rate.
static __device__ __constant__ uint64_t round_constant[24] = {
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

__device__ __forceinline__ uint64_t lane_word(uint64_t v, unsigned source) {
    return __shfl_sync(0xffffffffu, v, int(source));
}

__device__ __forceinline__ uint64_t keccak(uint64_t v, unsigned lane) {
    const unsigned x = lane % 5, y = lane < 25 ? lane / 5 : 0;
    // Five lanes per Keccak column. The unused lanes form a separate group.
    const unsigned column = lane < 25 ? 0x00108421u << x : 0xfe000000u;
    const unsigned source = (x + 3 * y) % 5 + 5 * x;
    const unsigned rot = rotation[source];
    for (unsigned i = 0; i < 24; ++i) {
        const uint64_t lo = __reduce_xor_sync(column, uint32_t(v));
        const uint64_t hi = __reduce_xor_sync(column, uint32_t(v >> 32));
        const uint64_t parity = lo | (hi << 32);
        const uint64_t c = lane_word(parity, (x + 1) % 5);
        const uint64_t theta = v ^ lane_word(parity, (x + 4) % 5) ^ ((c << 1) | (c >> 63));
        const uint64_t p = lane_word(theta, source);
        const uint64_t b = rot ? (p << rot) | (p >> (64 - rot)) : p;
        const uint64_t b1 = lane_word(b, (x + 1) % 5 + 5 * y);
        const uint64_t b2 = lane_word(b, (x + 2) % 5 + 5 * y);
        v = b ^ (~b1 & b2) ^ (lane == 0 ? round_constant[i] : 0);
    }
    return v;
}

struct DuplexWarp {
    uint64_t word;
    unsigned absorb_at, squeeze_at;

    __device__ DuplexWarp() : word(0), absorb_at(0), squeeze_at(17) {}

    __device__ explicit DuplexWarp(const Duplex& state)
        : word(threadIdx.x % 32 < 25 ? state.words[threadIdx.x % 32] : 0),
          absorb_at(state.absorb), squeeze_at(state.squeeze) {}

    __device__ void store(Duplex& state) const {
        const unsigned lane = threadIdx.x % 32;
        if (lane < 25) state.words[lane] = word;
        if (lane == 0) {
            state.absorb = absorb_at;
            state.squeeze = squeeze_at;
        }
    }

    // For these groups each lane already holds its corresponding input word.
    __device__ void absorb_words(uint64_t input, unsigned count) {
        const unsigned lane = threadIdx.x % 32;
        squeeze_at = 17;
        for (unsigned start = 0; start < count;) {
            if (absorb_at == 17) {
                word = keccak(word, lane);
                absorb_at = 0;
            }
            const unsigned take = min(count - start, 17 - absorb_at);
            const bool active = lane >= absorb_at && lane < absorb_at + take;
            const unsigned source = active ? start + lane - absorb_at : 0;
            const uint64_t next = lane_word(input, source);
            if (active) word = next;
            start += take;
            absorb_at += take;
        }
    }

    __device__ bool challenge(Ext& result) {
        const unsigned lane = threadIdx.x % 32;
        absorb_at = 0;
        if (squeeze_at == 17) {
            word = keccak(word, lane);
            squeeze_at = 0;
        }

        // Jolt ChallengeCodec for one Ext2<Prime64Offset59> squeezes a
        // fixed pool of four u64 words, then takes the first two below p.
        uint64_t candidates[4];
        if (squeeze_at <= 13) {
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) candidates[i] = lane_word(word, squeeze_at + i);
            squeeze_at += 4;
        } else {
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                if (squeeze_at == 17) {
                    word = keccak(word, lane);
                    squeeze_at = 0;
                }
                candidates[i] = lane_word(word, squeeze_at++);
            }
        }
        if (candidates[0] < modulus && candidates[1] < modulus) {
            result = {candidates[0], candidates[1]};
            return true;
        }
        unsigned selected = 0;
        uint64_t values[2] = {};
        for (const uint64_t candidate : candidates) {
            if (candidate < modulus) {
                values[selected++] = candidate;
                if (selected == 2) {
                    result = {values[0], values[1]};
                    return true;
                }
            }
        }
        result = {};
        return false;
    }
};

inline unsigned pooled_extension_words(unsigned count) {
    const unsigned needed = 2 * count;
    for (unsigned spare = 0;; ++spare) {
        unsigned log = 0;
        for (unsigned x = needed + spare - 1; x; x >>= 1) ++log;
        // Jolt's pooled rejection rule: 64 - ceil_log2(59) = 58.
        if ((spare + 1) * (58 - log) >= 161) return needed + spare;
    }
}

__device__ inline bool draw_extensions(DuplexWarp& transcript, Ext* output, unsigned count, unsigned candidates) {
    const unsigned lane = threadIdx.x % 32;
    transcript.absorb_at = 0;
    unsigned accepted = 0;
    while (candidates) {
        if (transcript.squeeze_at == 17) {
            transcript.word = keccak(transcript.word, lane);
            transcript.squeeze_at = 0;
        }
        const unsigned take = min(candidates, 17 - transcript.squeeze_at);
        const bool active = lane < take;
        const uint64_t value = lane_word(transcript.word, active ? transcript.squeeze_at + lane : 0);
        const unsigned mask = __ballot_sync(0xffffffffu, active && value < modulus);
        if (mask & (1u << lane)) {
            const unsigned index = accepted + __popc(mask & ((1u << lane) - 1));
            if (index < 2 * count) {
                if (index & 1) output[index / 2].c1 = value;
                else output[index / 2].c0 = value;
            }
        }
        accepted += __popc(mask);
        candidates -= take;
        transcript.squeeze_at += take;
    }
    return accepted >= 2 * count;
}

}  // namespace akita_cuda
