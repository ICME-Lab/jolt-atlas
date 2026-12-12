#include "chain/chain.h"
// Host differential test for the prover and verifier's actual PSC headers.
// Fixed coins exercise the algebra only. Upstream chain tests cover
// Fiat-Shamir.
#include "engine/sumcheck_cpu.h"
#include "field/field.h"
#include "iop/tests/toy_support.h"
#include "prover/hiding/psc_device.cuh"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <string>
using std::vector;
using Ex = blk::E;
using u32 = blk::u32;
using V = vector<Ex>;
static Ex eZ() { return Ex::zero(); }
static Ex eO() { return Ex::one(); }
static Ex small(unsigned a) { return Ex::from(blk::from_u64(a)); }
static Ex eInv(Ex a) { return blk::inv(a); }
struct Ops {
  static Ex zero() { return eZ(); }
  static Ex one() { return eO(); }
  static Ex small(unsigned x) { return ::small(x); }
  static Ex inv(Ex x) { return eInv(x); }
  static Ex add(Ex a, Ex b) { return a + b; }
  static Ex sub(Ex a, Ex b) { return a - b; }
  static Ex mul(Ex a, Ex b) { return a * b; }
  static bool eq(Ex a, Ex b) { return a == b; }
};
#ifndef SEGMENT_CHECK
// Substitute a known assignment to every affine variable. In cp_verify
// the resulting forms instead go to the segment commitment protocol.
struct Aff {
  Ex x{};
};
static Aff affC(Ex x) { return {x}; }
static V slots;
static Aff affSlot(u32 i) { return {slots.at(i)}; }
static Aff operator-(Aff a, Aff b) { return {a.x - b.x}; }
static void affAdd(Aff &a, Aff b, Ex c) { a.x += b.x * c; }
struct HFork {
  std::string G_;
  V masks, shown;
  Ex publicPart(Aff a) { return a.x; }
  void hide(u32 i, Ex v, Ex b) {
    shown.at(i) = v;
    slots.at(i) = v - b * masks.at(i);
  }
};
#endif
enum class RoundName { PSC_EPSILON, PSC_Y, PSC_VALUES };
struct Tr {
  V tape;
  Ex eps, beta;
  size_t pos = 0;
};
static Ex trSum(Tr &t) { return t.tape.at(t.pos++); }
static Ex trAnswer(Tr &t, RoundName) { return t.eps; }
static Ex trAnswerNotZero(Tr &t, RoundName) {
  assert(t.beta != eZ());
  return t.beta;
}
static void trEmpty(Tr &, RoundName) {}
static V trRead(Tr &t, unsigned n) {
  V v;
  while (n--)
    v.push_back(trSum(t));
  return v;
}
#ifdef SEGMENT_CHECK
static Ex product(const V &);
[[noreturn]] static void refuse(const std::string &s) {
  throw std::runtime_error(s);
}
#include "segment-check.h"
#else
[[noreturn]] static void refuse(const std::string &) { std::abort(); }
#include "verifier/src/vf_sumcheck_psc.h"

#endif
using Form = psc::Form;
static blk::TestRng rng(4378592);
static V randoms(size_t n) {
  V v(n);
  for (auto &x : v)
    for (auto &c : x.c)
      c = blk::from_u64(rng.word());
  return v;
}
static Ex product(const V &v) {
  Ex x = eO();
  for (auto a : v)
    x *= a;
  return x;
}
static void cross(Form f, unsigned d) {
  constexpr unsigned n = 5;
  const bool eq = psc::equality_weights(f);
  const auto z0 = randoms(n);
  V z = z0, coins = randoms(n + 2);
  if (f == Form::EQC)
    z[0] = eZ();
  vector<V> tables;
  vector<blk::ToyMap<Ex>> maps;
  for (unsigned j = 0; j < d; j++) {
    tables.push_back(randoms(1 << n));
    maps.push_back(blk::multilinear(tables.back()));
  }
  blk::Summand<Ex> s{d, 0, d,
                     [](const V &, const V &y) { return V{product(y)}; }};
  blk::SumClaim<Ex> claim;
  for (auto a : z)
    claim.vars.push_back(eq ? blk::Weight<Ex>::equality(a, d + 1)
                            : blk::Weight<Ex>::plain(d + 1));
  claim.target = blk::DefinitionSumcheck<Ex>(claim.vars, s, maps).sum();
  const auto pad = psc::slots(f, n, d, d, d);
  assert(blk::psc_masks(claim, s) == pad);
  V masks = randoms(pad);
#ifdef SEGMENT_CHECK
  if (clearMode)
    masks.assign(pad, eZ());
#endif
  auto mask = blk::mask_row(masks);
  blk::MaskLedger pl(blk::SendAccess::make(0, 0, pad));
  blk::ToyProverChannel<Ex> ch(blk::listed_coins(coins));
  blk::SumcheckCpu<Ex> ref(s, claim.vars, tables), cpu(s, claim.vars, tables);
  auto expected =
      blk::psc_prove(ch, blk::SumClaim<Ex>{claim.vars, {}, claim.target}, s,
                     ref, pl.take(pad), mask);
  V buf(pad * 3);
  std::copy(masks.begin(), masks.end(), buf.begin() + pad);
  psc::State<Ex> state{};
  auto deg = [&](int) { return (int)d; };
  buf[0] = psc::begin<Ops>(
      state, f, buf.data(), pad, n, [&](int i) { return z[i]; }, deg,
      claim.target, d);
  psc::took_eps(state, pad, coins[0]);
  for (unsigned i = 0; i < n; i++) {
    V c = cpu.round(), v = c, recovered(d + 1);
    v.erase(v.begin() + (f == Form::EQC ? 0 : 1));
    if (f == Form::SUM3)
      v[1] = blk::poly_at(c, -eO());
    if (f == Form::NODES)
      for (unsigned j = 2; j <= d; j++)
        v[j - 1] = blk::poly_at(c, small(j));
    psc::round<Ops>(state, f, pad, v.data(), d, state.slot, recovered.data());
    for (unsigned j = (f == Form::EQC); j <= d; j++)
      assert(recovered[j] == c[j]);
    psc::bind<Ops>(state, f, d, recovered.data(), coins[i + 1]);
    cpu.bind(coins[i + 1]);
  }
  V ends = cpu.end_values(), y(d + 1);
  y[0] = eO();
  for (unsigned j = 0; j < d; j++) {
    auto a = psc::inner_mask(state, pad, j);
    for (unsigned k = j + 1; k > 0; k--)
      y[k] = y[k] * ends[j] + y[k - 1] * a;
    y[0] *= ends[j];
  }
  psc::further<Ops>(state, pad, y.data() + 1, state.slot);
  psc::took_beta(state, pad, coins.back());
  for (unsigned j = 0; j < d; j++)
    state.slot[j] = psc::end_value<Ops>(state, pad, ends[j], j);
  buf.resize(pad);
  assert(buf == ch.tape);
  blk::MaskLedger vl(blk::SendAccess::make(0, 0, pad));
  blk::ToyVerifierChannel<Ex> vc(buf, blk::listed_coins(coins));
  blk::PscOutput<Ex> out;
  assert(blk::psc_verify(vc, blk::SumClaim<Ex>{claim.vars, {}, claim.target}, s,
                         vl.take(pad), out) &&
         vc.at_end());
  assert(blk::same_output(expected, out) &&
         blk::failing_row(out, s, maps, mask).empty());
  auto check = [&](const V &msg, Ex target) {
#ifdef SEGMENT_CHECK
    return check_segment(msg, target, coins, z, eq, d, masks, tables,
                         msg == buf && target == claim.target);
#else
    Tr t{msg, coins.front(), coins.back()};
    slots.assign(pad, eZ());
    HFork fork{"", masks, V(pad)};
    u32 at = 0;
    auto p = pscBegin(fork, t, at, affC(target));
    using W = blk::Weight<ExFieldAdapter>;
    for (unsigned i = 0; i < n; i++)
      pscRound(t, at, p, eq ? W::equality({z[i]}, d + 1) : W::plain(d + 1),
               [&] { return coins[i + 1]; });
    auto start = pscEnds(fork, t, at, p, d, d);
    assert(at == pad && t.pos == pad);
    Ex residual =
        pscRow(fork, p,
               product(V(fork.shown.begin() + start, fork.shown.end())))
            .x;
    return residual == eZ() &&
           std::equal(ends.begin(), ends.end(), slots.begin() + start);
#endif
  };
  assert(check(buf, claim.target));
  assert(!check(buf, claim.target + eO()));
  for (size_t i = 0; i < pad; i++) {
    V bad = buf;
    bad[i] += eO();
    assert(!check(bad, claim.target));
  }
  printf("form=%d degree=%u scalars=%zu bytes=%zu rejected=%zu\n", int(f), d,
         pad, pad * sizeof(Ex), pad + 1);
}
static void bench(unsigned k) {
  auto a = randoms(1 << k), b = randoms(1 << k), r = randoms(k);
  blk::Summand<Ex> s{2, 0, 2,
                     [](const V &, const V &y) { return V{y[0] * y[1]}; }};
  vector<blk::Weight<Ex>> weights(k, blk::Weight<Ex>::plain(3));
  vector<double> times;
  Ex result{};
  for (int rep = 0; rep < 10; rep++) {
    blk::SumcheckCpu<Ex> cpu(s, weights, {a, b});
    auto start = std::chrono::steady_clock::now();
    for (unsigned j = 0; j < k; j++) {
      V c = cpu.round();
      cpu.bind(r[j]);
      result += blk::poly_at(c, r[j]);
    }
    auto elapsed = std::chrono::steady_clock::now() - start;
    if (rep)
      times.push_back(
          std::chrono::duration<double, std::milli>(elapsed).count());
  }
  std::sort(times.begin(), times.end());
  printf("degree_E=%u k=%u median_ms=%.4f checksum=%llu\n", blk::E_DEGREE, k,
         times[4], (unsigned long long)result.c[0].v);
}
static void field_checks() {
  using namespace blk;
  Ex a{}, b{};
  u64 words[] = {P, 1, 2, 3};
  unsigned i = 0;
  auto next = [&]() { return words[i++]; };
  assert(!draw_E_straight(P, 1, 2, false, a));
  assert(draw_E_straight(1, 2, 3, false, a));
  assert(draw_E_from(next) == a && i == E_DEGREE + 1);
  assert(draw_E_straight(0, 0, P, false, b) == (E_DEGREE == 2));
  assert(!draw_E_straight(0, 0, 0, true, b));
  u8 bytes[E_BYTES];
  E_to_bytes(a, bytes);
  assert(E_from_bytes(bytes, b) && a == b);
  word_to_bytes(P, bytes + E_BYTES - 8);
  assert(!E_from_bytes(bytes, b) && b == eZ());
  if constexpr (E_DEGREE == 3 && P == 18446744073709551557ULL) {
    TestRng g(992);
    for (unsigned j = 0; j < 10000; j++) {
      for (auto &v : a.c)
        v = from_u64(g.word());
      for (auto &v : b.c)
        v = from_u64(g.word());
      __uint128_t t[5] = {};
      for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
          t[i + k] += (__uint128_t)a.c[i].v * b.c[k].v % P;
      for (int i = 4; i >= 3; i--) {
        t[i - 3] += t[i];
        t[i - 2] += t[i];
      }
      auto c = a * b;
      for (int i = 0; i < 3; i++)
        assert(c.c[i].v == t[i] % P);
      assert(a * inv(a) == eO());
    }
    puts("Akita Ext3 arithmetic checks=10000");
  }
  if constexpr (E_DEGREE == 2) {
    TestRng g(992);
    for (unsigned j = 0; j < 10000; j++) {
      for (auto &v : a.c)
        v = from_u64(g.word());
      for (auto &v : b.c)
        v = from_u64(g.word());
      if (!j)
        for (auto &v : a.c)
          v = F{P - 1};
      auto m = [&](int l, int r) {
        return (__uint128_t)a.c[l].v * b.c[r].v % P;
      };
      Ex x = a * b;
      assert(x.c[0].v == (m(0, 0) + 2 * m(1, 1)) % P &&
             x.c[1].v == (m(0, 1) + m(1, 0)) % P);
      assert(a * inv(a) == eO());
    }
    puts("Ext2 arithmetic checks=10000");
  }
}
int main() {
  field_checks();
  for (auto f :
       {Form::EQ2, Form::SUM2, Form::SUM3, Form::NODES, Form::EQ, Form::EQC})
    cross(f, f == Form::EQ2 || f == Form::SUM2 ? 2 : f == Form::SUM3 ? 3 : 4);
#ifdef SEGMENT_CHECK
  puts("random mask equations passed; dropping nonzero masks rejected");
  clearMode = true;
  for (auto f :
       {Form::EQ2, Form::SUM2, Form::SUM3, Form::NODES, Form::EQ, Form::EQC})
    cross(f, f == Form::EQ2 || f == Form::SUM2 ? 2 : f == Form::SUM3 ? 3 : 4);
  puts("Direct agrees with cubic residuals; zero masks passed; owner change, "
       "dropped term, target change, missing "
       "slot and unpaid claim rejected per form");
#else
  for (unsigned k : {10, 14, 16})
    bench(k);
#endif
}
