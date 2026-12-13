#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "fp64.cuh"

namespace omega {
using X = akita_cuda::Ext;
using H = std::array<uint8_t, 32>;
using Payload = std::array<uint64_t, 32>;
using T = std::array<uint64_t, 6 * 128>;
using P = std::array<X, 3>;
using R = std::array<X, 5>;
using Alpha = std::array<X, 6>;
constexpr X one{1, 0};
AKITA_HD X range(X x) {
    X y = x * (x - X{3, 0});
    return y * (y + X{2, 0});
}
static_assert(sizeof(X) == 16 && sizeof(P) == 48 && sizeof(R) == 80);
Payload begin(unsigned k, size_t m, unsigned columns, const void *omega);
void partial(unsigned c, const void *g, T &sums);
void start(const Alpha &alpha, const X *s);
void message(unsigned q, R &r, P *p);
void bind(unsigned q, X x);
X value();
std::vector<uint8_t> open(const H &context, const X *statement);
}
