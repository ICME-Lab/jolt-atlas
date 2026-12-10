#include "round_math.cuh"

#include <cassert>
#include <iostream>
#include <random>

using namespace qwen_cuda;

static bool equal(Ext l, Ext r) { return l.c0 == r.c0 && l.c1 == r.c1; }

int main() {
    std::mt19937_64 rng(37);
    auto field = [&] { return Ext{rng() % akita_cuda::modulus, rng() % akita_cuda::modulus}; };
    for (unsigned trial = 0; trial < 1024; ++trial) {
        const Ext e0 = trial % 3 == 0 ? one : field();
        const Ext e1 = trial % 3 == 0 ? one : (trial % 3 == 1 ? zero : field());
        RoundSums weighted{};
        const Ext points[]{zero, one, Ext{2, 0}, Ext{3, 0}, field()};
        Ext reference[5]{};
        for (unsigned hi = 0; hi < 3; ++hi) {
            const Ext upper = field();
            for (unsigned lo = 0; lo < 9; ++lo) {
                const Ext lower = field();
                RoundProducts products;
                for (unsigned term = 0; term < 7; ++term) {
                    const Ext coefficient = field(), a0 = field(), a1 = field();
                    const Ext b0 = field(), b1 = field();
                    products.add(coefficient, a0, a1, b0, b1, is_zero(e1));
                    for (unsigned i = 0; i < 5; ++i) {
                        const Ext point = points[i];
                        const Ext a = akita_cuda::fold(a0, a1, point);
                        const Ext b = akita_cuda::fold(b0, b1, point);
                        reference[i] = reference[i] + upper * lower * coefficient * a * b *
                            akita_cuda::fold(e0, e1, point);
                    }
                }
                weighted = weighted + products.value() * (upper * lower);
            }
        }
        const Ext claim = reference[0] + reference[1];
        const RoundSamples result = compress(weighted, claim, e0, e1);
        assert(equal(result.at_zero, reference[0]));
        assert(equal(result.at_two, reference[2]));
        assert(equal(result.at_three, reference[3]));
        for (unsigned i = 0; i < 5; ++i) {
            assert(equal(evaluate(result, claim, points[i], trial % 3 != 0), reference[i]));
        }
    }
    std::cout << "1024 weighted, unweighted and zero-equality rounds match direct evaluation\n";
}
