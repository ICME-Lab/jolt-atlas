#pragma once

#include "sumcheck.cuh"

namespace akita_cuda {

template <typename Input>
static __device__ __forceinline__ const uint8_t* digit_bytes(Input input) {
    return input.indirect_digits ? *reinterpret_cast<const uint8_t* const*>(input.digits) : input.digits;
}

template <typename Input>
static __device__ __forceinline__ int read_digit(Input input, size_t index) {
    if (index >= input.live_digits) return 0;
    const size_t bit = index * input.digit_bits;
    const unsigned shift = bit % 8;
    const auto* bytes = digit_bytes(input);
    unsigned word = bytes[bit / 8];
    if (shift + input.digit_bits > 8) word |= unsigned(bytes[bit / 8 + 1]) << 8;
    const unsigned mask = (1u << input.digit_bits) - 1;
    const unsigned sign = 1u << (input.digit_bits - 1);
    const unsigned digit = (word >> shift) & mask;
    return int(digit ^ sign) - int(sign);
}

template <typename Input>
static __device__ __forceinline__ int tensor_ring_digit(Input input, size_t ring_start, unsigned degree,
                                                        unsigned coefficient) {
    const unsigned quarter = degree / 4;
    const unsigned i = coefficient % quarter;
    const unsigned stripe = coefficient / quarter;
    if (stripe == 0 || stripe == 2) return read_digit(input, ring_start + stripe * quarter + 2 * i);
    const int low = read_digit(input, ring_start + 2 * i + 1);
    const int high = read_digit(input, ring_start + 2 * quarter + 2 * i + 1);
    return high + (stripe == 1 ? low : -low);
}

struct PackedDigitPair {
    int left, right;
};

// Adjacent packed digits often share a byte. Decode their common byte span once.
template <typename Input>
static __device__ __forceinline__ PackedDigitPair read_digit_pair(Input input, size_t index) {
    if (index + 1 >= input.live_digits) return {read_digit(input, index), 0};
    const size_t bit = index * input.digit_bits;
    const unsigned shift = bit % 8;
    const unsigned end = shift + 2 * input.digit_bits;
    const auto* bytes = digit_bytes(input) + bit / 8;
    unsigned word = bytes[0];
    if (end > 8) word |= unsigned(bytes[1]) << 8;
    if (end > 16) word |= unsigned(bytes[2]) << 16;
    const unsigned sign = 1u << (input.digit_bits - 1);
    const unsigned mask = 2 * sign - 1;
    const unsigned left = (word >> shift) & mask;
    const unsigned right = (word >> (shift + input.digit_bits)) & mask;
    return {int(left ^ sign) - int(sign), int(right ^ sign) - int(sign)};
}

static __device__ __forceinline__ Ext eq_coordinate(Ext t, Ext x) {
    return Ext{1, 0} - t + (t + t - Ext{1, 0}) * x;
}

static __device__ __forceinline__ Ext eq_table(const Ext* point, unsigned bits, size_t index) {
    Ext weight{1, 0};
    for (unsigned bit = 0; bit < bits; ++bit) {
        const Ext r = point[bit];
        weight = weight * ((index >> bit & 1) ? r : Ext{1, 0} - r);
    }
    return weight;
}

static __device__ __forceinline__ Ext shuffle_down(Ext value, unsigned step) {
    return {__shfl_down_sync(0xffffffffu, value.c0, step),
            __shfl_down_sync(0xffffffffu, value.c1, step)};
}

static __device__ void atomic_field_add(uint64_t* target, uint64_t addend) {
    auto* address = reinterpret_cast<unsigned long long*>(target);
    uint64_t previous = atomicCAS(address, 0ull, 0ull);
    for (;;) {
        const uint64_t old = atomicCAS(address, previous, add(previous, addend));
        if (old == previous) return;
        previous = old;
    }
}

static __device__ void atomic_ext_add(Ext* target, Ext value) {
    if (value.c0) atomic_field_add(&target->c0, value.c0);
    if (value.c1) atomic_field_add(&target->c1, value.c1);
}

// Each partial column sum fits in 32 bits: at most 32 packed 24-bit
// pieces contribute. Recombine them with the same wide reduction as Fp64.
static __device__ uint64_t warp_field_sum(unsigned group, uint64_t value) {
    const uint64_t low = __reduce_add_sync(group, unsigned(value & 0xffffffu));
    const uint64_t mid = __reduce_add_sync(group, unsigned(value >> 24 & 0xffffffu));
    const uint64_t high = __reduce_add_sync(group, unsigned(value >> 48));
    const uint64_t prefix = low + (mid << 24);
    const uint64_t total = prefix + (high << 48);
    return reduce({total, (high >> 16) + (total < prefix)});
}

}  // namespace akita_cuda
