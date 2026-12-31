#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define AKITA_HD __host__ __device__ __forceinline__
#else
#define AKITA_HD inline
#endif

namespace akita_cuda {

constexpr uint64_t modulus = uint64_t{0} - 59;

AKITA_HD uint64_t add(uint64_t a, uint64_t b) {
    const uint64_t sum = a + b;
    const uint64_t corrected = sum + 59;
    return sum < a || corrected < sum ? corrected : sum;
}

AKITA_HD uint64_t sub(uint64_t a, uint64_t b) {
    return a - b - (a < b ? 59 : 0);
}

struct Wide {
    uint64_t lo, hi;
};

AKITA_HD Wide wide(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return {a * b, __umul64hi(a, b)};
#else
    const __uint128_t result = __uint128_t(a) * b;
    return {uint64_t(result), uint64_t(result >> 64)};
#endif
}

// Replace every carry beyond bit 63 by 59 modulo p. The upper word of
// 59 * hi, plus the carry from the low-word addition, is at most 59.
AKITA_HD uint64_t reduce(Wide value) {
    const Wide scaled = wide(value.hi, 59);
    const uint64_t low = scaled.lo + value.lo;
    const uint64_t correction = 59 * (scaled.hi + (low < scaled.lo));
    const uint64_t sum = low + correction;
    return sum < low ? sum + 59 : (sum >= modulus ? sum - modulus : sum);
}

AKITA_HD uint64_t reduce_pair(Wide a, Wide b) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t hi = a.hi + b.hi;
    const uint64_t carried = hi + (lo < a.lo);
    const bool overflow = hi < a.hi || carried < hi;
    return add(reduce({lo, carried}), overflow ? 59 * 59 : 0);
}

// An exact sum of fewer than 2^64 base-field products fits in 192 bits.
struct DotProduct {
    uint64_t lo{}, mid{}, hi{};

    AKITA_HD void accumulate(uint64_t a, uint64_t b) {
        const Wide term = wide(a, b);
        const uint64_t old_lo = lo;
        lo += term.lo;
        const uint64_t upper = mid + term.hi;
        hi += upper < mid;
        mid = upper + (lo < old_lo);
        hi += mid < upper;
    }

    AKITA_HD uint64_t value() const {
        return reduce({lo, hi ? reduce({mid, hi}) : mid});
    }
};

struct alignas(16) Ext {
    uint64_t c0, c1;
};

AKITA_HD Ext operator+(Ext a, Ext b) { return {add(a.c0, b.c0), add(a.c1, b.c1)}; }
AKITA_HD Ext operator-(Ext a, Ext b) { return {sub(a.c0, b.c0), sub(a.c1, b.c1)}; }

// Jolt's Ext2<TwoNr> multiplication: double a coefficient before widening,
// then reduce the accumulated pair exactly once for each output coordinate.
AKITA_HD Ext operator*(Ext a, Ext b) {
    return {
        reduce_pair(wide(a.c0, b.c0), wide(add(a.c1, a.c1), b.c1)),
        reduce_pair(wide(a.c0, b.c1), wide(a.c1, b.c0)),
    };
}

AKITA_HD Ext square(Ext a) {
    const uint64_t cross = reduce(wide(a.c0, a.c1));
    return {reduce_pair(wide(a.c0, a.c0), wide(add(a.c1, a.c1), a.c1)), add(cross, cross)};
}

AKITA_HD Ext signed_digit(int value) {
    return {value < 0 ? modulus - uint64_t(-value) : uint64_t(value), 0};
}

AKITA_HD Ext fold(Ext left, Ext right, Ext r) { return left + r * (right - left); }

}  // namespace akita_cuda
