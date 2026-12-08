#include "sparse_rank.cuh"
#include "stage2_math.cuh"
#include "commitment_math.cuh"
#include "range_math.cuh"
#include "physical_math.cuh"

#include <cassert>
#include <random>

using namespace akita_cuda;
using U128 = __uint128_t;

static uint64_t product(uint64_t a, uint64_t b) { return (U128(a) * b) % modulus; }

static Ext multiply(Ext a, Ext b) {
    return {uint64_t((U128(product(a.c0, b.c0)) + 2 * U128(product(a.c1, b.c1))) % modulus),
            uint64_t((U128(product(a.c0, b.c1)) + product(a.c1, b.c0)) % modulus)};
}

static bool same(Ext a, Ext b) { return a.c0 == b.c0 && a.c1 == b.c1; }

static void compare(Ext a, Ext b) {
    assert(same(a * b, multiply(a, b)));
    assert(same(square(a), multiply(a, a)));
    assert(add(a.c0, b.c0) == (U128(a.c0) + b.c0) % modulus);
    assert(sub(a.c0, b.c0) == (U128(a.c0) + modulus - b.c0) % modulus);
}

template <unsigned Degree>
static void compare_range(Ext left, Ext right, Ext weight, Ext at) {
    Ext all[4]{}, high[4]{};
    range_terms<Degree>(all, left, right, weight);
    range_terms<Degree, false>(high, left, right, weight);
    Ext expected = weight;
    const Ext x = fold(left, right, at);
    for (unsigned i = 0; i < Degree; ++i) expected = expected * (x - range_image(i));
    Ext partial{};
    for (unsigned i = Degree; i > 0; --i) partial = (partial + all[i - 1]) * at;
    assert(same(partial + weight * range_polynomial<Degree>(left), expected));
    for (unsigned i = 1; i < Degree; ++i) assert(same(all[i], high[i]));
}

template <typename Random, typename Field>
static void compare_prefix(Random& random, const Field& field) {
    for (unsigned bits = 1; bits <= 3; ++bits) {
        const QuadLayout layout{bits};
        const Ext tau1 = field(), tau2 = field(), r0 = field(), r1 = field();
        const Ext mass = field();
        int digits[8];
        Ext values[8];
        unsigned even = 0, odd = 0, delta = 0;
        for (unsigned i = 0; i < 8; ++i) {
            digits[i] = int(random() & layout.mask()) - (1 << (bits - 1));
            values[i] = signed_digit(digits[i]);
        }
        for (unsigned i = 0, stride = 1; i < 4; ++i, stride *= layout.radix()) {
            even |= unsigned(digits[i] + (1 << (bits - 1))) << (i * bits);
            odd |= unsigned(digits[4 + i] + (1 << (bits - 1))) << (i * bits);
            delta += unsigned(digits[4 + i] - digits[i] + int(layout.mask())) * stride;
        }
        for (unsigned round = 0; round < 3; ++round) {
            const auto actual = norm_class_terms(layout, even, mass, {}, tau1, tau2, r0, r1, round)
                              + norm_class_terms(layout, odd, {}, mass, tau1, tau2, r0, r1, round)
                              + (round == 2 ? norm_delta_terms(layout, delta, mass, r0, r1) : Partial{});
            Partial expected{};
            for (unsigned i = 0; i < (4u >> round); ++i) {
                Ext weight = mass;
                if (round == 0) weight = weight * (i & 1 ? tau1 : one - tau1);
                if (round < 2) weight = weight * (i >> (1 - round) ? tau2 : one - tau2);
                expected = expected + pair_terms({values[2 * i], {}}, {values[2 * i + 1], {}}, weight, false);
            }
            assert(same(actual.range_one, expected.range_one));
            assert(same(actual.range_linear, expected.range_linear));
            assert(same(actual.range_quadratic, expected.range_quadratic));
            for (unsigned i = 0; i < (4u >> round); ++i)
                values[i] = fold(values[2 * i], values[2 * i + 1], round == 0 ? r0 : r1);
        }
        const Ext a = field(), b = field(), l = field(), r = field(), u = field(), v = field();
        const auto left = pair_terms({a, l * u}, {b, r * u}, {});
        const auto right = pair_terms({r0, l * v}, {r1, r * v}, {});
        const auto combined = relation_moment_terms(a * u + r0 * v, b * u + r1 * v, l, r);
        assert(same(combined.relation_one, left.relation_one + right.relation_one));
        assert(same(combined.relation_quadratic, left.relation_quadratic + right.relation_quadratic));
    }
}

static void compare_physical(std::mt19937_64& random) {
    for (unsigned trial = 0; trial < 1000; ++trial) {
        __int128 expected = 0;
        Wide value{};
        for (unsigned limb = 0; limb < 14; ++limb) {
            const int digit = int(random() % 16) - 8;
            expected = 16 * expected + digit;
            value = append_digit(value, 4, digit);
        }
        Ext field{};
        const auto actual = physical_value(value, field);
        const U128 magnitude = expected < 0 ? -expected : expected;
        const uint64_t residue = magnitude % modulus;
        assert(field.c0 == (expected < 0 && residue ? modulus - residue : residue));
        assert(field.c1 == 0 && !actual.overflow);
        const U128 square = magnitude * magnitude;
        assert(actual.sum.lo == uint64_t(square) && actual.sum.hi == uint64_t(square >> 64));
    }
    Ext field{};
    assert(physical_value({0, 1}, field).overflow);
    assert(add_norm({{UINT64_MAX, UINT64_MAX}, 0}, {{1, 0}, 0}).overflow);
}

template <unsigned Count>
static void check_commit_crt(std::mt19937_64& random, bool wide_fourth = false) {
    const auto crt = commit_crt(Count, wide_fourth);
    U128 product = 1;
    for (unsigned i = 0; i < Count; ++i) product *= crt.primes[i].value;
    for (unsigned i = 0; i < 10000; ++i) {
        const U128 x = i < 5 ? product / 2 + i - 2
                             : ((U128(random()) << 64) | random()) % product;
        uint32_t residues[Count];
        for (unsigned j = 0; j < Count; ++j) {
            const auto prime = crt.primes[j];
            residues[j] = x % prime.value;
            const uint64_t a = i == 0 ? UINT64_MAX : random();
            assert(commit_reduce(a, prime) == a % prime.value);
            const uint32_t b = random() % prime.value;
            assert(commit_mul(residues[j], commit_twiddle(b, prime.value), prime.value)
                   == uint64_t(residues[j]) * b % prime.value);
        }
        const uint64_t expected = x <= product / 2 ? x % modulus : (x + modulus - product % modulus) % modulus;
        assert(commit_reconstruct(residues, crt) == expected);
    }
}

template <unsigned Count>
static void check_matrix_limb_split(std::mt19937_64& random) {
    const auto matrix_split = commit_decomposition(Count, commit_matrix_limb_bits(Count));
    for (unsigned i = 0; i < 1000; ++i) {
        const uint64_t x = i < 5 ? modulus / 2 + i - 2 : random() % modulus;
        uint64_t limbs[Count];
        for (unsigned limb = 0; limb < Count; ++limb) {
            const int64_t digit = commit_wide_digit(x, limb, matrix_split);
            limbs[limb] = digit < 0 ? modulus - uint64_t(-digit) : uint64_t(digit);
        }
        assert(commit_merge_matrix_limbs(limbs) == x);
    }
}

static void check_commitment_math(std::mt19937_64& random) {
    check_commit_crt<3>(random);
    check_commit_crt<4>(random);
    check_commit_crt<4>(random, true);
    check_commit_crt<2>(random);
    bool wide_fourth = false;
    assert(commit_prime_count(2048, 2048, 32768, wide_fourth) == 4 && !wide_fourth);
    assert(commit_prime_count(2048, 2048, 76695844, wide_fourth) == 4 && wide_fourth);
    assert(commit_prime_count(2048, UINT32_MAX, UINT32_MAX, wide_fourth) == 0);
    assert(commit_split_fits(256, 2048, 4, 2));
    assert(commit_split_fits(1024, 1024, 4, 2));
    assert(!commit_split_fits(2048, 2048, 32768, 2));
    static_assert((commit_wide_fourth_prime - 1) % 4096 == 0);
    const auto small_prime = commit_crt(4).primes[3];
    for (int digit = -32768; digit < 32768; ++digit) {
        const int prime = int(small_prime.value);
        assert(commit_signed_residue(digit, small_prime) == unsigned((digit % prime + prime) % prime));
    }
    check_matrix_limb_split<2>(random);
    check_matrix_limb_split<3>(random);
    for (const unsigned log_basis : {3, 5, 6, 16}) {
        const unsigned count = (64 + log_basis - 1) / log_basis;
        const auto decompose = commit_decomposition(count, log_basis);
        for (unsigned i = 0; i < 1000; ++i) {
            const uint64_t x = i < 5 ? decompose.threshold + i - 2 : random() % modulus;
            __int128 sum = 0, factor = 1;
            for (unsigned digit = 0; digit < count; ++digit) {
                const int value = commit_digit(x, digit, decompose);
                assert(value >= -(1 << (log_basis - 1)) && value < (1 << (log_basis - 1)));
                sum += value * factor;
                factor <<= log_basis;
            }
            const __int128 expected = x > decompose.threshold ? __int128(x) - modulus : __int128(x);
            assert(sum == expected);
        }
    }
}

static void check_sparse_rank() {
    const uint64_t message[]{0x8941123fdef2340a, 0x89d235cb122388ab, 0x9782398abc09efd2};
    using akita_cuda::Rank;
    for (unsigned first = 0; first < 65; ++first) {
        for (unsigned count = 0; count <= 128; ++count) {
            Rank expected = 0;
            for (unsigned i = 0; i < count; ++i) {
                const unsigned bit = first + i;
                expected |= Rank((message[bit / 64] >> (bit % 64)) & 1) << i;
            }
            assert(akita_cuda::read_rank(message, first, count) == expected);
        }
    }
    // Exhaust the colex order on a small shell and an independent complement.
    constexpr unsigned rows = 9, pm1 = 3, pm2 = 2;
    Rank table[4][rows]{};
    for (unsigned n = 0; n < rows; ++n) {
        table[0][n] = 1;
        for (unsigned k = 1; k <= pm1 && k <= n; ++k)
            table[k][n] = table[k][n - 1] + table[k - 1][n - 1];
    }
    struct Position { uint16_t position; };
    for (unsigned c = 2, rank = 0; c < 8; ++c)
        for (unsigned b = 1; b < c; ++b)
            for (unsigned a = 0; a < b; ++a, ++rank) {
                unsigned available[5]{}, count = 0;
                for (unsigned i = 0; i < 8; ++i)
                    if (i != a && i != b && i != c) available[count++] = i;
                for (unsigned y = 1, r = 0; y < 5; ++y) for (unsigned x = 0; x < y; ++x, ++r) {
                    Rank first, second;
                    assert(akita_cuda::split_rank(rank + 56 * r, 56, 560, pm2, first, second));
                    Position terms[pm1 + pm2]{};
                    akita_cuda::unrank(first, &table[0][0], rows, 8, pm1, terms);
                    akita_cuda::unrank(second, &table[0][0], rows, 5, pm2, terms + pm1);
                    akita_cuda::map_complement(terms, pm1, pm2);
                    assert(terms[0].position == a && terms[1].position == b && terms[2].position == c);
                    assert(terms[3].position == available[x] && terms[4].position == available[y]);
                }
            }
    Rank first, second;
    assert(!akita_cuda::split_rank(560, 56, 560, pm2, first, second));
    const Rank base = (Rank{1} << 70) + 3;
    assert(akita_cuda::split_rank(2 * base + 9, base, 3 * base, pm2, first, second));
    assert(first == 9 && second == 2);
}

int main() {
    check_sparse_rank();
    constexpr uint64_t edge[] = {0, 1, 59, 1ull << 32, 1ull << 63, modulus - 2, modulus - 1};
    for (auto a : edge) for (auto b : edge) for (auto c : edge) for (auto d : edge) {
        compare({a, b}, {c, d});
    }
    std::mt19937_64 random(0xb300);
    check_commitment_math(random);
    DotProduct dot{};
    uint64_t expected = 0;
    for (unsigned i = 0; i < 100000; ++i) {
        const uint64_t a = i % 2 ? modulus - 1 : random() % modulus;
        const uint64_t b = i % 2 ? modulus - 1 : random() % modulus;
        dot.accumulate(a, b);
        expected = (U128(expected) + product(a, b)) % modulus;
        assert(dot.value() == expected);
    }
    compare_physical(random);
    auto field = [&] { return Ext{random() % modulus, random() % modulus}; };
    for (unsigned i = 0; i < 1000; ++i) compare_prefix(random, field);
    for (unsigned i = 0; i < 100000; ++i) {
        compare(field(), field());
        compare_range<2>(field(), field(), field(), field());
        compare_range<4>(field(), field(), field(), field());
        const int a = int(random() % 256) - 128;
        const int b = int(random() % 256) - 128;
        const Ext l = field(), r = field(), eq = field(), x = field();
        const auto round = digit_terms(a, b, l, r, eq);
        const auto dense = pair_terms({signed_digit(a), l}, {signed_digit(b), r}, eq);
        assert(same(round.range_one, dense.range_one));
        assert(same(round.range_linear, dense.range_linear));
        assert(same(round.range_quadratic, dense.range_quadratic));
        assert(same(round.relation_one, dense.relation_one));
        assert(same(round.relation_quadratic, dense.relation_quadratic));
        const Ext witness = fold(signed_digit(a), signed_digit(b), x);
        const Ext constant = eq * (signed_digit(a) * (signed_digit(a) + one));
        assert(same(constant + x * (round.range_linear + x * round.range_quadratic),
                    eq * (witness * (witness + one))));
        const Ext prefix = field(), tau = field();
        const auto eval = [&](Ext t) {
            const Ext w = fold(signed_digit(a), signed_digit(b), t);
            const Ext weight = fold(l, r, t);
            const Ext equality = one - tau + (tau + tau - one) * t;
            return prefix * eq * equality * (w * (w + one)) + w * weight;
        };
        const auto poly = coefficients(round, eval({}) + eval(one), prefix, tau);
        assert(same(eval(x), poly.constant + x * (poly.linear + x * (poly.quadratic + x * poly.cubic))));
        const Ext bl = field(), br = field();
        const auto extra = sparse_terms({signed_digit(a), l}, {signed_digit(b), r}, bl, br);
        const auto eval_sparse = [&](Ext t) {
            const Ext w = fold(signed_digit(a), signed_digit(b), t);
            return w * fold(l, r, t) + fold(bl, br, t) * (w * (w + one));
        };
        const auto sparse_constant = eval_sparse({});
        const auto sparse_linear = extra.relation_one - sparse_constant -
                                   extra.relation_quadratic - extra.range_quadratic;
        assert(same(eval_sparse(x), sparse_constant + x * (sparse_linear +
                    x * (extra.relation_quadratic + x * extra.range_quadratic))));
    }
}
