#include "bridge.cpp"
#include <random>
#include <cassert>
#include <iostream>
using namespace omega;
int main() {
    std::mt19937_64 rng(0x9a017aU);
    auto sample = [&]() { return X{rng() % akita_cuda::modulus, rng() % akita_cuda::modulus}; };
    auto gold = [&]() { return E::from(blk::from_u64(rng()), blk::from_u64(rng()), blk::from_u64(rng())); };
    unsigned cells = 0, rows = 0;
    for (unsigned trial = 0; trial < 96; trial++) {
        unsigned k = 1 + trial % 12, N = 1u << k, m = trial % 3 == 0 ? N : (1 + rng() % N);
        Words g(N), omega(N);
        for (size_t i = 0; i < m; i++) {
            g[i] = gold();
            omega[i] = gold();
            if (trial % 4 == 0)
                for (F &v : omega[i].c)
                    v = blk::from_u64(0xffffffff00000000ull);
            if (trial % 7 == 0)
                for (F &v : g[i].c)
                    v = blk::from_u64(0xffffffff00000000ull);
        }
        X b[7], r[30];
        Alpha alpha;
        for (auto &a : alpha)
            a = sample();
        for (auto &a : b)
            a = sample();
        for (auto &a : r)
            a = sample();
        auto bw = weights(7, b);
        T table{};
        E d = E::zero();
        X z{}, left_sum{};
        std::vector<X> L(N), right(N);
        for (unsigned i = 0; i < m; i++) {
            d = d + g[i] * omega[i];
            ++rows;
            for (unsigned h = 0; h < 128; h++) {
                uint64_t v = h < 96 ? (omega[i].c[h / 32].v >> (2 * (h % 32))) & 3 : rng() % 4;
                assert(eq(range(X{v, 0}), X{}));
                ++cells;
                right[i] = right[i] + bw[h] * X{v, 0};
                for (unsigned j = 0; j < 6; j++) {
                    unsigned u = g[i].c[j / 2].v >> (32 * (j % 2));
                    table[j * 128 + h] += u * v;
                    if (h == 0)
                        L[i] = L[i] + alpha[j] * X{u, 0};
                }
            }
            z = z + L[i] * right[i];
        }
        assert(reconstruct(table) == d);
        assert(eq(project(table, alpha, bw), z));
        for (unsigned q = k; q--;) {
            P t{};
            R v{};
            unsigned h = 1u << q;
            X direct{};
            for (unsigned i = 0; i < h; i++) {
                for (unsigned a = 0; a < 3; a++)
                    t[a] = t[a] + akita_cuda::fold(L[i], L[i + h], X{a, 0}) *
                                      akita_cuda::fold(right[i], right[i + h], X{a, 0});
                for (unsigned a = 0; a < 5; a++)
                    v[a] = v[a] + range(akita_cuda::fold(right[i], right[i + h], X{a, 0}));
                L[i] = akita_cuda::fold(L[i], L[i + h], r[q]);
                right[i] = akita_cuda::fold(right[i], right[i + h], r[q]);
                direct = direct + range(right[i]);
            }
            assert(eq(interpolate(v, r[q]), direct));
            assert(eq(t[0] + t[1], z));
            z = interpolate(t, r[q]);
        }
        assert(eq(L[0], terminal(g, m, alpha, k, r)) && eq(z, L[0] * right[0]));
        X extra = one;
        for (unsigned j = k; j < 22; j++)
            extra = extra * (one - r[j]);
        assert(eq(terminal(g, m, alpha, 22, r), L[0] * extra));
    }
    std::cout << "cases=96 rows=" << rows << " digits=" << cells
              << " reconstruct=ok projection=ok interpolation=ok terminal=ok padded=ok\n";
}
