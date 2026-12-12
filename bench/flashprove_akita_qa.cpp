// Mac: ssl=/opt/homebrew/opt/openssl@3
// c++ -std=c++17 -O3 -Icuda/qwen/build/akita-grouped -I$ssl/include bench/flashprove_akita_qa.cpp -L$ssl/lib -lcrypto -o /tmp/qa && /tmp/qa
// Synthetic qa reduction only. The digest identifies the fixture, not an Akita proof.
#include "fp64.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <openssl/evp.h>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>
using namespace akita_cuda;
using V = std::vector<Ext>;
constexpr Ext one{1, 0};
bool same(Ext x, Ext y) { return x.c0 == y.c0 && x.c1 == y.c1; }
Ext power(Ext a, uint64_t n) {
    Ext v = one;
    for (; n; n >>= 1, a = square(a))
        if (n & 1)
            v = v * a;
    return v;
}
Ext inv(Ext a) {
    Ext conj{a.c0, sub(0, a.c1)};
    Ext v = conj * power(a * conj, modulus - 2);
    assert(same(a * v, one));
    return v;
}
V eq(const V &point) {
    V t{one};
    for (auto r : point) {
        int m = t.size();
        t.resize(2 * m);
        for (int i = 0; i < m; i++) {
            t[i + m] = t[i] * r;
            t[i] = t[i] - t[i + m];
        }
    }
    return t;
}
constexpr int rows = (65536 + 2) / 3, cols = 1536, chunk = 512;
using Digest = std::array<unsigned char, 32>;
struct Statement {
    Digest fixture;
    uint64_t segment;
    Ext chi, target;
    V L;
};
struct Round {
    Ext g0, g2;
};
struct Proof {
    std::array<Round, 9> rounds;
    std::array<Ext, 3> values;
};
struct Opening {
    V point;
    std::array<Ext, 3> values;
};

// Test-only Fiat-Shamir transcript. Bind public data before the first message.
struct Transcript {
    std::vector<unsigned char> bytes;
    void append(uint64_t a) {
        for (int i = 0; i < 8; i++)
            bytes.push_back(a >> (8 * i));
    }
    void append(Ext a) {
        append(a.c0);
        append(a.c1);
    }
    explicit Transcript(const Statement &s) {
        for (auto c : "qa-column-v1")
            bytes.push_back(c);
        bytes.insert(bytes.end(), s.fixture.begin(), s.fixture.end());
        append(s.segment);
        append(s.chi);
        append(s.target);
        for (auto l : s.L)
            append(l);
    }
    Ext next(Round g) {
        append(g.g0);
        append(g.g2);
        Digest d{};
        if (EVP_Digest(bytes.data(), bytes.size(), d.data(), nullptr, EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("digest failed");
        auto field = [&](int start) {
            uint64_t v = 0;
            for (int i = start; i < start + 16; i++)
                v = reduce(wide(v, 256)), v = add(v, d[i]);
            return v;
        };
        return {field(0), field(16)};
    }
};
struct RowPoint {
    V point;
    Ext scale = one;
    explicit RowPoint(Ext chi) {
        for (Ext a = power(chi, 128); point.size() < 15; a = square(a)) {
            scale = scale * (one + a);
            point.push_back(a * inv(one + a));
        }
    }
};
Proof prove(const Statement &s, const std::vector<uint64_t> &qa) {
    RowPoint r(s.chi);
    V rw = eq(r.point), P(cols), L = s.L;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            P[j] = P[j] + rw[i] * Ext{qa[i * cols + j], 0};
    Proof proof{};
    Transcript tr(s);
    int n = chunk;
    for (auto &msg : proof.rounds) {
        for (int b = 0; b < 3; b++)
            for (int j = 0; j < n; j += 2) {
                int k = b * chunk + j;
                msg.g0 = msg.g0 + r.scale * P[k] * L[k];
                msg.g2 = msg.g2 + r.scale * fold(P[k], P[k + 1], {2, 0}) * fold(L[k], L[k + 1], {2, 0});
            }
        Ext z = tr.next(msg);
        n /= 2;
        for (int b = 0; b < 3; b++)
            for (int j = 0; j < n; j++) {
                int k = b * chunk + 2 * j;
                for (auto t : {&P, &L})
                    (*t)[b * chunk + j] = fold((*t)[k], (*t)[k + 1], z);
            }
    }
    for (int b = 0; b < 3; b++)
        proof.values[b] = P[b * chunk];
    return proof;
}
// Success only yields pending claims. They must still be authenticated by the PCS.
std::optional<Opening> reduce_claim(const Statement &s, const Proof &proof) {
    if (s.L.size() != cols)
        return {};
    RowPoint r(s.chi);
    Transcript tr(s);
    Ext target = s.target;
    V cp;
    for (auto msg : proof.rounds) {
        Ext g1 = target - msg.g0, z = tr.next(msg);
        cp.push_back(z);
        target = msg.g0 + z * (g1 - msg.g0) + z * (z - one) * inv({2, 0}) * (msg.g2 - g1 - g1 + msg.g0);
    }
    V cw = eq(cp);
    Ext final{};
    for (int b = 0; b < 3; b++) {
        Ext weight{};
        for (int j = 0; j < chunk; j++)
            weight = weight + cw[j] * s.L[b * chunk + j];
        final = final + r.scale * weight * proof.values[b];
    }
    if (!same(final, target))
        return {};
    // Row bits first, then column bits, little-endian on each axis.
    r.point.insert(r.point.end(), cp.begin(), cp.end());
    return Opening{r.point, proof.values};
}
int main() {
    std::mt19937_64 gen(423);
    std::vector<uint64_t> qa(rows * cols);
    for (auto &v : qa)
        v = gen() & ((1ULL << 58) - 1);
    for (int j = 0; j < cols; j++)
        qa[(rows - 1) * cols + j] &= (1 << 18) - 1;
    Digest digest{};
    if (EVP_Digest(qa.data(), qa.size() * 8, digest.data(), nullptr, EVP_sha256(), nullptr) != 1)
        return 1;
    for (uint64_t segment = 0; segment < 2; segment++) {
        Statement s{digest, segment, {gen() % modulus, gen() % modulus}, {}, V(cols)};
        for (auto &l : s.L)
            for (int u = 0; u < 128; u++)
                l = l * s.chi + signed_digit(int(gen() % 3) - 1);
        Ext x = power(s.chi, 128), w = one;
        for (int i = 0; i < rows; i++, w = w * x) {
            Ext t{};
            for (int j = 0; j < cols; j++)
                t = t + s.L[j] * Ext{qa[i * cols + j], 0};
            s.target = s.target + w * t;
        }
        auto proof = prove(s, qa);
        auto claim = reduce_claim(s, proof);
        assert(claim && claim->point.size() == 24);
        // Independent dense evaluation oracle, logical zero padding to 2^15 rows.
        V rw = eq(V(claim->point.begin(), claim->point.begin() + 15));
        V cw = eq(V(claim->point.begin() + 15, claim->point.end()));
        for (int b = 0; b < 3; b++) {
            Ext y{};
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < chunk; j++)
                    y = y + rw[i] * cw[j] * Ext{qa[i * cols + b * chunk + j], 0};
            assert(same(y, claim->values[b]));
        }
        int rejected = 0;
        auto reject = [&](const Statement &in, const Proof &p) {
            if (reduce_claim(in, p))
                throw std::runtime_error("mutation passed");
            rejected++;
        };
        for (int i = 0; i < 9; i++) {
            auto p = proof;
            p.rounds[i].g0 = p.rounds[i].g0 + one;
            reject(s, p);
            p = proof;
            p.rounds[i].g2 = p.rounds[i].g2 + one;
            reject(s, p);
        }
        for (int b = 0; b < 3; b++) {
            auto p = proof;
            p.values[b] = p.values[b] + one;
            reject(s, p);
        }
        auto bad = s;
        bad.target = bad.target + one;
        reject(bad, proof);
        bad = s;
        bad.segment ^= 1;
        reject(bad, proof);
        bad = s;
        bad.fixture[0] ^= 1;
        reject(bad, proof);
        bad = s;
        bad.L[0] = bad.L[0] + one;
        reject(bad, proof);
        bad = s;
        bad.chi = bad.chi + one;
        reject(bad, proof);
        // C: illustrative geometry, not a validated Akita schedule.
        // i = inner + 256*position + 8192*slab, block=(column,slab).
        Ext c{};
        for (int slab = 0; slab < 3; slab++) {
            V inner(256), pos(32), blocks(cols);
            for (int l = 0; l < 256; l++)
                inner[l] = power(x, l);
            for (int p = 0; p < 32; p++)
                pos[p] = power(x, 256 * p);
            for (int j = 0; j < cols; j++)
                blocks[j] = power(x, 8192 * slab) * s.L[j];
            for (int k = 0; k < 8192 && slab * 8192 + k < rows; k++) {
                Ext t{};
                for (int j = 0; j < cols; j++)
                    t = t + blocks[j] * Ext{qa[(slab * 8192 + k) * cols + j], 0};
                c = c + inner[k % 256] * pos[k / 256] * t;
            }
        }
        assert(same(c, s.target));
        // Validated full geometry: 2048 * 128 = 8 padded columns per block.
        // Check the rank across blocks before the first three column rounds.
        constexpr int m = 8;
        for (int b = 0; b < 3; ++b) {
            V a(s.L.begin() + b * chunk, s.L.begin() + (b + 1) * chunk);
            int rank = 0;
            for (int j = 0; j < m; ++j) {
                int pivot = rank;
                while (pivot < chunk / m && same(a[pivot * m + j], Ext{}))
                    ++pivot;
                if (pivot == chunk / m)
                    continue;
                for (int k = j; k < m; ++k)
                    std::swap(a[rank * m + k], a[pivot * m + k]);
                Ext inverse = inv(a[rank * m + j]);
                for (int h = rank + 1; h < chunk / m; ++h) {
                    Ext factor = a[h * m + j] * inverse;
                    for (int k = j; k < m; ++k)
                        a[h * m + k] = a[h * m + k] - factor * a[rank * m + k];
                }
                ++rank;
            }
            assert(rank == m);
        }
        Transcript replay(s);
        Ext partial = s.target;
        V low;
        for (int j = 0; j < 3; ++j) {
            auto msg = proof.rounds[j];
            Ext g1 = partial - msg.g0, z = replay.next(msg);
            partial = msg.g0 + z * (g1 - msg.g0) +
                      z * (z - one) * inv({2, 0}) * (msg.g2 - g1 - g1 + msg.g0);
            low.push_back(z);
        }
        V e = eq(low), high(cols / m);
        for (int j = 0; j < cols; ++j)
            high[j / m] = high[j / m] + e[j % m] * s.L[j];
        // The first three columns witness full row rank of the 3 by 64
        // coefficient matrix after low-bit interpolation. Also check C0.
        auto check_mix = [&](const V &v, int stride) {
            auto a = [&](int b, int h) { return v[b * stride + h]; };
            Ext det{};
            for (int j = 0; j < 3; ++j) {
                int k = (j + 1) % 3, l = (j + 2) % 3;
                det = det + a(0, j) * (a(1, k) * a(2, l) - a(1, l) * a(2, k));
            }
            assert(!same(det, Ext{}));
            // Perturb two partials in the kernel of the fixed mixture (1,r,r^2).
            Ext r = low[0];
            int changed = 0;
            for (int h = 0; h < stride; ++h) {
                Ext delta0 = r, delta1 = Ext{} - one;
                assert(same(delta0 + r * delta1, Ext{}));
                changed += !same(a(0, h) * delta0 + a(1, h) * delta1, Ext{});
            }
            assert(changed == stride);
        };
        check_mix(high, chunk / m);
        check_mix(s.L, chunk);
        // Keep the polynomial address until after the low-column projection.
        // The fourth polynomial is public zero padding on both sides.
        constexpr int H = chunk / m;
        V values(4 * H), coefficients = high;
        coefficients.resize(4 * H);
        for (int i = rows - 1; i >= 0; --i)
            for (int h = 0; h < 3 * H; h++) {
                Ext v{};
                for (int t = 0; t < m; ++t)
                    v = v + e[t] * Ext{qa[i * cols + h * m + t], 0};
                values[h] = values[h] * x + v;
            }
        Ext indexed{};
        for (int i = 0; i < 4 * H; ++i)
            indexed = indexed + values[i] * coefficients[i];
        assert(same(indexed, partial));
        // Reduce the two polynomial-index bits first. Check the resulting
        // block vector against an independently formed equality projection.
        auto tr = replay;
        tr.append(uint64_t(0x43524544));
        V index_point;
        Ext running = partial;
        for (int n : {4, 2}) {
            Round msg{};
            for (int b = 0; b < n; b += 2)
                for (int h = 0; h < H; ++h) {
                    int i = b * H + h;
                    msg.g0 = msg.g0 + values[i] * coefficients[i];
                    msg.g2 = msg.g2 + fold(values[i], values[i+H], {2,0}) *
                                          fold(coefficients[i], coefficients[i+H], {2,0});
                }
            Ext r = tr.next(msg), g1 = running - msg.g0;
            running = msg.g0 + r * (g1 - msg.g0) +
                      r * (r - one) * inv({2,0}) * (msg.g2 - g1 - g1 + msg.g0);
            index_point.push_back(r);
            for (auto v : {&values, &coefficients})
                for (int b = 0; b < n / 2; ++b)
                    for (int h = 0; h < H; ++h) {
                        int i = 2 * b * H + h;
                        (*v)[b * H + h] = fold((*v)[i], (*v)[i+H], r);
                    }
        }
        V mix = eq(index_point);
        Ext reduced{};
        for (int h = 0; h < H; ++h) {
            Ext expected{};
            for (int b = 0; b < 3; ++b)
                expected = expected + mix[b] * high[b*H+h];
            assert(same(expected, coefficients[h]));
            assert(!same(expected, Ext{}));
            reduced = reduced + expected * values[h];
        }
        assert(same(reduced, running));
        // A cancelling perturbation survives the terminal scalar check.
        // A proof must bind both projections to the initial commitments.
        auto forged_values = values;
        forged_values[0] = forged_values[0] + coefficients[1];
        forged_values[1] = forged_values[1] - coefficients[0];
        Ext forged_scalar{};
        for (int h = 0; h < H; ++h)
            forged_scalar = forged_scalar + coefficients[h] * forged_values[h];
        assert(!same(forged_values[0], values[0]) && same(forged_scalar, running));
        Ext hybrid{};
        for (int i = rows - 1; i >= 0; --i) {
            Ext t{};
            for (int j = 0; j < cols; ++j)
                t = t + high[j / m] * e[j % m] * Ext{qa[i * cols + j], 0};
            hybrid = hybrid * x + t;
        }
        assert(same(hybrid, partial));
        std::cout << "segment=" << segment << " live=" << rows * cols << " target=" << c.c0 << "," << c.c1
                  << " B_rounds=9 pending_evaluations=3 oracle=PASS rejected=" << rejected
                  << " illustrative_C=PASS full_ranks=8,8,8 hybrid_rounds=3 hybrid_scalar=PASS C3_rank=3 C0_rank=3 mix_collisions=64+512 C_Index=192 C_Reduce=64 extra_rounds=2 reduced_scalar=PASS cancelling_pair_preserves_scalar=true\n";
    }
}
