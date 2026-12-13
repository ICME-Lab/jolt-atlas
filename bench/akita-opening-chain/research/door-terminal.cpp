// Geometry control only. Goldilocks coefficient words from a published
// proof are test vectors in Akita fp64, never a converted statement.
#include "field/field.h"
#include "fp64.cuh"
#include <array>
#include <cassert>
#include <chrono>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <vector>
using akita_cuda::Ext;
using blk::E;
using blk::F;
constexpr size_t bits = 19, N = 1 << bits;
struct Tensor {
  E a, b;
};
static Tensor times(Tensor t, E x, Ext y) {
  auto p = t.a * x, q = t.b * x;
  return {p * F{y.c0} + q * F{blk::BaseField::add(y.c1, y.c1)},
          p * F{y.c1} + q * F{y.c0}};
}
static Ext project(E x) {
  return Ext{x.c[0].v, 0} + Ext{x.c[1].v, 0} * Ext{171, 29} +
         Ext{x.c[2].v, 0} * Ext{43, 211};
}
static Ext project(Tensor t, E c) {
  return project(t.a * c) + Ext{0, 1} * project(t.b * c);
}
struct Term {
  size_t reader, owner, R, K, start;
  std::string name;
  std::vector<E> lo, hi, col;
};
static std::array<Ext, bits> z;
static std::array<Ext, N> eq;
// Index row j of a column at address x+j. Carry is from x+j, borrow
// is from (R-1)-j. Final carry selects the next independently opened chunk.
static std::array<Tensor, 2> low_column(const Term &t, size_t x) {
  std::array<Tensor, 4> s{};
  s[0].a = E::one();
  for (size_t i = 0; i < t.lo.size(); i++) {
    std::array<Tensor, 4> next{};
    for (size_t state = 0; state < 4; state++)
      for (size_t j = 0; j < 2; j++) {
        size_t sum = ((x >> i) & 1) + j + (state & 1);
        size_t borrow = (((t.R - 1) >> i) & 1) < j + (state >> 1);
        auto &v = next[2 * borrow + (sum >> 1)];
        auto u = times(s[state], j ? t.hi[i] : t.lo[i],
                       (sum & 1) ? z[i] : Ext{1, 0} - z[i]);
        v.a += u.a;
        v.b += u.b;
      }
    s = next;
  }
  return {s[0], s[1]};
}
static std::array<Tensor, 2> column(const Term &t, size_t x) {
  auto s = low_column(t, x);
  std::array<Tensor, 2> out{};
  for (size_t carry = 0; carry < 2; carry++) {
    size_t i = t.lo.size(), addr = (x >> i) + carry;
    Ext w{1, 0};
    for (; i < bits; i++, addr >>= 1)
      w = w * ((addr & 1) ? z[i] : Ext{1, 0} - z[i]);
    auto u = times(s[carry], E::one(), w);
    out[addr].a += u.a;
    out[addr].b += u.b;
  }
  return out;
}
int main(int argc, char **argv) {
  assert(argc == 2 && sizeof(E) == 24);
  std::ifstream in(argv[1], std::ios::binary);
  assert(in);
  auto read = [&](void *p, size_t n) {
    if (n && !in.read((char *)p, n))
      std::abort();
  };
  std::vector<Term> ts;
  using Id = std::pair<size_t, std::string>;
  std::map<Id, std::array<size_t, 3>> offsets;
  std::map<Id, size_t> ends;
  size_t cells = 0, columns = 0, shared = 0;
  while (in.peek() != EOF) {
    size_t v[6];
    read(v, sizeof v);
    auto [reader, owner, len, r, k, b] = v;
    assert(owner <= reader && r && k && b <= bits && r <= size_t(1) << b);
    Term t{reader, owner, r, k, 0, std::string(len, ' '), {}, {}, {}};
    read(t.name.data(), len);
    t.lo.resize(b);
    t.hi.resize(b);
    t.col.resize(k);
    read(t.lo.data(), 24 * b);
    read(t.hi.data(), 24 * b);
    read(t.col.data(), 24 * k);
    Id id{owner, t.name};
    auto &end = ends[{
        owner, t.name == "U3"
                   ? "eval"
                   : (t.name == "ZZ" || t.name == "BZ" ? "range" : "matrix")}];
    if (!offsets.count(id)) {
      assert(reader == owner);
      offsets[id] = {end, r, k};
      end += r * k;
    }
    auto [start, rows, cols] = offsets.at(id);
    assert(rows == r && cols == k);
    t.start = start;
    ts.push_back(std::move(t));
    cells += r * k;
    columns += k;
    shared += reader != owner;
  }
  assert(ts.size() == 73 && columns == 2322424);
  eq[0] = {1, 0};
  for (size_t i = 0; i < bits; i++) {
    z[i] = {31 + 13 * i, 47 + 3 * i};
    for (size_t j = 0; j < (1UL << i); j++) {
      eq[j + (1UL << i)] = eq[j] * z[i];
      eq[j] = eq[j] - eq[j + (1UL << i)];
    }
  }
  using Clock = std::chrono::steady_clock;
  double dense = 0, dp = 0, cached = 0;
  size_t states = 0;
  size_t crossed = 0;
  for (auto &t : ts) {
    std::vector<Ext> want(2 + (t.start + t.K * t.R) / N), got(want.size());
    auto start = Clock::now();
    std::vector<E> row(t.R, E::one());
    for (size_t j = 0; j < t.R; j++)
      for (size_t i = 0; i < t.lo.size(); i++)
        row[j] *= (j >> i & 1) ? t.hi[i] : t.lo[i];
    for (size_t c = 0; c < t.K; c++)
      for (size_t j = 0; j < t.R; j++) {
        size_t a = t.start + c * t.R + j;
        want[a / N] = want[a / N] + project(row[j] * t.col[c]) * eq[a % N];
      }
    auto mid = Clock::now();
    for (size_t c = 0; c < t.K; c++) {
      size_t a = t.start + c * t.R;
      crossed += a % N + t.R > N;
      auto p = column(t, a % N);
      for (size_t k = 0; k < 2; k++)
        got[a / N + k] = got[a / N + k] + project(p[k], t.col[c]);
    }
    auto stop = Clock::now();
    // Low bits repeat with period stride/gcd(stride,R). Upper bits
    // advance monotonically. Reuse the unchanged product suffix.
    const size_t b = t.lo.size(), stride = 1UL << b,
                 period = stride / std::gcd(t.R, stride);
    std::vector<std::array<Tensor, 2>> low;
    for (size_t i = 0; i < std::min(period, t.K); i++)
      low.push_back(low_column(t, (t.start + i * t.R) % stride));
    states += low.size();
    std::vector<Ext> fast(want.size());
    std::array<std::array<Ext, bits + 1>, 2> suffix{};
    size_t last[2] = {N, N};
    for (size_t c = 0; c < t.K; c++) {
      const size_t a = t.start + c * t.R;
      for (size_t k = 0; k < 2; k++) {
        if (k && a % stride + t.R <= stride)
          continue;
        const size_t index = (a / stride + k), addr = (index * stride) % N;
        auto &v = suffix[k];
        v[bits] = {1, 0};
        size_t diff = addr ^ last[k];
        if (diff) {
          size_t top = std::min<size_t>(bits, 64 - __builtin_clzll(diff));
          for (size_t i = top; i-- > b;)
            v[i] = v[i + 1] * ((addr >> i & 1) ? z[i] : Ext{1, 0} - z[i]);
          last[k] = addr;
        }
        auto &u = fast[index * stride / N];
        u = u + project(low[c % period][k], t.col[c]) * v[b];
      }
    }
    cached += std::chrono::duration<double>(Clock::now() - stop).count();
    for (size_t i = 0; i < want.size(); i++)
      assert(want[i].c0 == fast[i].c0 && want[i].c1 == fast[i].c1);

    dense += std::chrono::duration<double>(mid - start).count();
    dp += std::chrono::duration<double>(stop - mid).count();
    for (size_t i = 0; i < want.size(); i++)
      assert(want[i].c0 == got[i].c0 && want[i].c1 == got[i].c1);
  }
  printf("cached_states=%zu cached_s=%.6f ", states, cached);
  printf("terms=%zu arrays=%zu reused_terms=%zu columns=%zu term_cells=%zu "
         "column_crossings=%zu dense_s=%.6f carry_s=%.6f matched=1\n",
         ts.size(), offsets.size(), shared, columns, cells, crossed, dense, dp);
}
