#pragma once
#include "sampled.h"
#include <vector>
using namespace sample;
using u = uint64_t;
using Vec = std::vector<u>;
u addG(u a, u b) {
  u x = a + b;
  return x < a ? x + (0xffffffffULL) : x >= gold ? x - gold : x;
}
u mulG(u a, u b) { return __uint128_t(a) * b % gold; }
u power(u a, u b) {
  u r = 1;
  for (; b; b >>= 1, a = mulG(a, a))
    if (b & 1)
      r = mulG(r, a);
  return r;
}
void ntt(Vec &a, bool inv) {
  int n = a.size();
  for (int i = 1, j = 0; i < n; ++i) {
    int k = n >> 1;
    for (; j & k; k >>= 1)
      j ^= k;
    j ^= k;
    if (i < j)
      std::swap(a[i], a[j]);
  }
  for (int L = 1; L < n; L *= 2) {
    u d = power(7, (gold - 1) / (L * 2));
    if (inv)
      d = power(d, gold - 2);
    for (int i = 0; i < n; i += L * 2) {
      u w = 1;
      for (int j = 0; j < L; ++j, w = mulG(w, d)) {
        auto x = a[i + j], y = mulG(a[i + j + L], w);
        a[i + j] = addG(x, y);
        a[i + j + L] = x >= y ? x - y : gold - (y - x);
      }
    }
  }
  if (inv) {
    u dn = power(n, gold - 2);
    for (auto &e : a)
      e = mulG(e, dn);
  }
}
Vec extend(const Vec &a) {
  Vec c = a, y = a;
  ntt(c, true);
  for (int j = 1; j < 4; ++j) {
    Vec v = c;
    u d = power(7, (gold - 1) / (4 * C) * j), p = 1;
    for (auto &x : v) {
      x = mulG(x, p);
      p = mulG(p, d);
    }
    ntt(v, false);
    y.insert(y.end(), v.begin(), v.end());
  }
  return y;
}
