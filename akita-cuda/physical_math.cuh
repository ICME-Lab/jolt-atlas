#pragma once

#include "fp64.cuh"

namespace akita_cuda {

AKITA_HD Wide append_digit(Wide value, unsigned bits, int digit) {
    Wide shifted{value.lo << bits, (value.hi << bits) | (value.lo >> (64 - bits))};
    const uint64_t low = shifted.lo + uint64_t(digit);
    return {low, shifted.hi - (digit < 0) + (low < shifted.lo)};
}

struct ExactNorm {
    Wide sum;
    unsigned overflow;
};

AKITA_HD ExactNorm add_norm(ExactNorm a, ExactNorm b) {
    const uint64_t low = a.sum.lo + b.sum.lo;
    const uint64_t high = a.sum.hi + b.sum.hi;
    const uint64_t carried = high + (low < a.sum.lo);
    return {{low, carried}, a.overflow | b.overflow | unsigned(high < a.sum.hi || carried < high)};
}

AKITA_HD ExactNorm physical_value(Wide value, Ext& field) {
    const bool negative = value.hi >> 63;
    const Wide magnitude = negative ? Wide{uint64_t(0) - value.lo, ~value.hi + (value.lo == 0)} : value;
    const uint64_t residue = reduce(magnitude);
    field = {negative ? sub(0, residue) : residue, 0};
    return {wide(magnitude.lo, magnitude.lo), unsigned(magnitude.hi != 0)};
}

}  // namespace akita_cuda
