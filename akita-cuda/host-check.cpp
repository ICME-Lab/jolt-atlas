#include "stage2_math.cuh"
#include "range_math.cuh"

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

int main() {
    constexpr uint64_t edge[] = {0, 1, 59, 1ull << 32, 1ull << 63, modulus - 2, modulus - 1};
    for (auto a : edge) for (auto b : edge) for (auto c : edge) for (auto d : edge) {
        compare({a, b}, {c, d});
    }
    std::mt19937_64 random(0xb300);
    auto field = [&] { return Ext{random() % modulus, random() % modulus}; };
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
