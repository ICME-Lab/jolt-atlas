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

}  // namespace akita_cuda
