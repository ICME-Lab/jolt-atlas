#pragma once

#include "fp64.cuh"

namespace akita_cuda {

struct CommitPrime {
    uint32_t value;
    uint64_t reciprocal;
};

AKITA_HD uint32_t commit_reduce(uint64_t x, CommitPrime p) {
    const uint64_t quotient = wide(x, p.reciprocal).hi;
    const uint64_t remainder = x - quotient * p.value;
    return uint32_t(remainder >= p.value ? remainder - p.value : remainder);
}

AKITA_HD uint32_t commit_signed_residue(int value, CommitPrime prime) {
    uint32_t magnitude = value < 0 ? uint32_t(-int64_t(value)) : uint32_t(value);
    if (magnitude >= prime.value) magnitude = commit_reduce(magnitude, prime);
    return value < 0 && magnitude ? prime.value - magnitude : magnitude;
}

AKITA_HD uint32_t commit_add(uint32_t a, uint32_t b, uint32_t p) {
    const uint32_t sum = a + b;
    return sum >= p ? sum - p : sum;
}

AKITA_HD uint32_t commit_sub(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

struct CommitTwiddle {
    uint32_t value, shoup;
};

AKITA_HD uint32_t commit_mul(uint32_t x, CommitTwiddle w, uint32_t p) {
    const uint32_t quotient = uint64_t(x) * w.shoup >> 32;
    const uint32_t residue = x * w.value - quotient * p;
    return residue >= p ? residue - p : residue;
}

struct CommitCrt {
    CommitPrime primes[4];
    CommitTwiddle inverses[4][4];
    uint64_t product_in_field;
};

template <unsigned Count>
AKITA_HD uint64_t commit_reconstruct(uint32_t (&digits)[Count], const CommitCrt& crt) {
    // Centered mixed-radix reconstruction as in Akita and mxx MatrixCrt.cu.
    #pragma unroll
    for (unsigned i = 0; i < Count; ++i) {
        #pragma unroll
        for (unsigned j = i + 1; j < Count; ++j) {
            const auto prime = crt.primes[j];
            digits[j] = commit_mul(commit_sub(digits[j], commit_reduce(digits[i], prime), prime.value),
                                   crt.inverses[i][j], prime.value);
        }
    }
    bool negative = false;
    uint64_t value = 0;
    #pragma unroll
    for (unsigned i = 0; i < Count; ++i) {
        const uint32_t p = crt.primes[i].value;
        const uint32_t digit = digits[i];
        negative = digit == p / 2 ? negative : digit > p / 2;
    }
    #pragma unroll
    for (unsigned i = Count; i-- > 0;) {
        value = add(reduce(wide(value, crt.primes[i].value)), digits[i]);
    }
    return sub(value, negative ? crt.product_in_field : 0);
}

struct CommitDecomposition {
    uint64_t threshold;
    Wide positive_bias, negative_bias;
    unsigned log_basis;
};

AKITA_HD uint64_t commit_digit_bits(uint64_t residue, unsigned level, CommitDecomposition d) {
    const Wide bias = residue > d.threshold ? d.negative_bias : d.positive_bias;
    const uint64_t lo = residue + bias.lo;
    const uint64_t hi = bias.hi + (lo < residue);
    const unsigned shift = level * d.log_basis;
    uint64_t bits;
    if (shift >= 64) bits = hi >> (shift - 64);
    else {
        bits = lo >> shift;
        if (shift + d.log_basis > 64) bits |= hi << (64 - shift);
    }
    return bits;
}

AKITA_HD int64_t commit_wide_digit(uint64_t residue, unsigned level, CommitDecomposition d) {
    const uint64_t base = uint64_t{1} << d.log_basis;
    return int64_t(commit_digit_bits(residue, level, d) & (base - 1)) - int64_t(base / 2);
}

AKITA_HD int commit_digit(uint64_t residue, unsigned level, CommitDecomposition d) {
    const unsigned base = 1u << d.log_basis;
    return int(commit_digit_bits(residue, level, d) & (base - 1)) - int(base / 2);
}

inline CommitDecomposition commit_decomposition(unsigned count, unsigned log_basis) {
    using U128 = unsigned __int128;
    uint64_t threshold = modulus / 2;
    const U128 base = U128{1} << log_basis;
    U128 bias = 0;
    for (unsigned i = 0; i < count; ++i) bias |= (base / 2) << (i * log_basis);
    if (count * log_basis == 64) {
        const U128 asymmetric = (base / 2 - 1) * (U128{UINT64_MAX} / (base - 1));
        if (asymmetric < threshold) threshold = uint64_t(asymmetric);
    }
    const U128 negative = bias - modulus;
    return {threshold, {uint64_t(bias), uint64_t(bias >> 64)},
            {uint64_t(negative), uint64_t(negative >> 64)}, log_basis};
}

AKITA_HD constexpr unsigned commit_matrix_limb_bits(unsigned count) {
    return (65 + count - 1) / count;
}

template <unsigned Count>
AKITA_HD uint64_t commit_merge_matrix_limbs(const uint64_t (&limbs)[Count]) {
    uint64_t value = limbs[0];
    #pragma unroll
    for (unsigned i = 1; i < Count; ++i)
        value = add(value, reduce(wide(limbs[i], uint64_t{1} << (i * commit_matrix_limb_bits(Count)))));
    return value;
}

inline uint32_t commit_pow(uint32_t x, uint32_t power, uint32_t p) {
    uint32_t result = 1;
    for (; power; power >>= 1, x = uint64_t(x) * x % p) {
        if (power & 1) result = uint64_t(result) * x % p;
    }
    return result;
}

inline CommitTwiddle commit_twiddle(uint32_t x, uint32_t p) {
    return {x, uint32_t((uint64_t(x) << 32) / p)};
}

inline constexpr uint32_t commit_primes[] = {1073692673, 1073668097, 1073655809, 12289};
inline constexpr uint32_t commit_wide_fourth_prime = 998244353;

inline bool commit_split_fits(unsigned degree, unsigned columns, unsigned bound, unsigned limbs) {
    using U128 = unsigned __int128;
    const U128 twice_bound = (U128{1} << commit_matrix_limb_bits(limbs)) * degree * columns * bound;
    return twice_bound < U128{commit_primes[0]} * commit_primes[1];
}

inline unsigned commit_prime_count(unsigned degree, unsigned columns, unsigned bound, bool& wide_fourth) {
    using U128 = unsigned __int128;
    const U128 factor = U128{2} * degree * columns * bound;
    const U128 product = U128{commit_primes[0]} * commit_primes[1] * commit_primes[2];
    wide_fourth = false;
    if (factor <= (product - 1) / (modulus - 1)) return 3;
    if (factor <= (product * commit_primes[3] - 1) / (modulus - 1)) return 4;
    if (factor > (product * commit_wide_fourth_prime - 1) / (modulus - 1)) return 0;
    wide_fourth = true;
    return 4;
}

inline CommitCrt commit_crt(unsigned count, bool wide_fourth = false) {
    CommitCrt crt{};
    crt.product_in_field = 1;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t p = i == 3 && wide_fourth ? commit_wide_fourth_prime : commit_primes[i];
        crt.primes[i] = {p, UINT64_MAX / p};
        crt.product_in_field = reduce(wide(crt.product_in_field, p));
        for (unsigned j = 0; j < i; ++j) {
            crt.inverses[j][i] = commit_twiddle(commit_pow(crt.primes[j].value % p, p - 2, p), p);
        }
    }
    return crt;
}

} // namespace akita_cuda
