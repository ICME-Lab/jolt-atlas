// Host scaffolding around pinned verifier slices. Capture close(eq) before
// the original PCS. All challenges and layouts here are test inputs.
#include "iop/laid.h"
#include "req-slice.h"
#include <stdexcept>
#include <fstream>
#include "fp64.cuh"
using std::string;
using u64 = blk::u64;
using u8 = blk::u8;
static bool isZ(Ex x) { return x == eZ(); }
static Ex toBlkE(Ex x) { return x; }
#include "engine-slice.h"
#include "verifier/src/vf_sumcheck_psc.h"
struct Tail2 {
  bool link = true, walked = false;
  struct Node {
    bool outside = false;
  };
  vector<Node> nt;
  u32 used = 0;
};
using Owner = std::pair<size_t, string>;
struct Capture {
  blk::ReqEquation eq;
  bool close(const blk::ReqEquation &v) {
    eq = v;
    return true;
  }
};
struct Segment {
  bool done = false, handed = true;
  vector<Owner> *arrayOf;
  size_t written = 0, rowsCut = 0, terms = 0;
  double sDoor = 0, sClose = 0;
  Capture *check;
};
static Segment *currentSegment;
static double now() { return 0; }
static void linkRefused(Tr &) { std::abort(); }
static size_t expectedRows;
static void trBatchRows(Tr &, u64 rows) { assert(rows == expectedRows); }
#include "door-slice.h"
static Ex at(const blk::IndexWeights &w, size_t j) {
  if (w.values)
    return w.values->at(j);
  assert(!w.written_out() && w.lo.size() == w.hi.size());
  Ex v = eO();
  for (size_t i = 0; i < w.lo.size(); i++)
    v *= ((j >> i) & 1 ? w.hi : w.lo)[i];
  return v;
}
static bool clearMode = false;
static bool check_segment(const V &msg, Ex target, const V &coins, const V &z,
                          bool eq, unsigned d, const V &masks,
                          const vector<V> &tables, bool honest) {
  const size_t pad = masks.size();
  Tr tr{msg, coins.front(), coins.back()};
  HFork F;
  F.slots(pad);
  u32 slot = 0;
  auto p = pscBegin(F, tr, slot, affC(target));
  using W = blk::Weight<ExFieldAdapter>;
  for (unsigned i = 0; i < 5; i++)
    pscRound(tr, slot, p, eq ? W::equality({z[i]}, d + 1) : W::plain(d + 1),
             [&] { return coins[i + 1]; });
  auto first = pscEnds(F, tr, slot, p, d, d);
  assert(slot == pad && tr.pos == pad);
  V shown(F.vp.begin() + first, F.vp.end());
  auto row = pscRow(F, p, product(shown));
  F.planClaimsF = 1 + d;
  F.kapMapF.assign(F.planClaimsF, 0);
  F.batchBy(
      blk::E::from(blk::from_u64(71), blk::from_u64(19), blk::from_u64(83)));
  F.lin(row);
  vector<Owner> owners;
  for (u32 j = 0; j < d; j++) {
    owners.emplace_back(j % 2, "matrix" + std::to_string(j / 2));
    HTree tree;
    tree.R = 8;
    tree.K = 4;
    HRow r;
    r.L.assign(4, eZ());
    r.rowForm = j % 2 == 0;
    r.rowPoint = {coins[3], coins[2], coins[1]};
    for (unsigned i = 0; i < 8; i++) {
      Ex v = eO();
      for (unsigned k = 0; k < 3; k++)
        v *= i >> k & 1 ? coins[k + 1] : eO() - coins[k + 1];
      r.coef.push_back(v);
    }
    tree.rows.push_back(r);
    F.trees.push_back(tree);
    Aff end = affSlot(first + j);
    for (unsigned c = 0; c < 4; c++) {
      Ex v = (c & 1 ? coins[4] : eO() - coins[4]) *
             (c & 2 ? coins[5] : eO() - coins[5]);
      affAdd(end, affEnt(j, 0, c), -v);
    }
    F.lin(end);
  }
  Tail2 T;
  T.nt.resize(d);
  T.used = slot;
  Capture capture;
  Segment s;
  s.arrayOf = &owners;
  s.check = &capture;
  currentSegment = &s;
  expectedRows = F.planClaimsF;
  doorH(F, T, tr, 0);
  currentSegment = nullptr;
  const auto &claim = capture.eq;
  assert(s.done && claim.on_masks.size() == pad && s.rowsCut == d / 2);
  // Compare Direct on base limbs to the cubic equation. Fixed test weights
  // are for differential checks only. Production draws follow commitment.
  using L = akita_cuda::Ext;
  auto project = [](Ex v) {
    return L{v.c[0].v, 0} + L{13, 53} * L{v.c[1].v, 0} +
           L{17, 97} * L{v.c[2].v, 0};
  };
  auto residual = [&](const blk::ReqEquation &a, bool zero) {
    Ex v = -a.target;
    L mapped = project(v);
    auto accumulate = [&](Ex coefficient, Ex value) {
      v += coefficient * value;
      for (unsigned k = 0; k < 3; k++)
        mapped =
            mapped + project(coefficient * Ex::theta(k)) * L{value.c[k].v, 0};
    };
    if (!zero)
      for (size_t i = 0; i < pad; i++)
        accumulate(a.on_masks[i], masks[i]);
    for (const auto &t : a.terms) {
      auto j = std::find(owners.begin(), owners.end(), Owner{t.born, t.array}) -
               owners.begin();
      for (size_t c = 0; c < 4; c++)
        for (size_t i = 0; i < 8; i++)
          accumulate(t.scale * at(t.on_rows, i) * at(t.on_columns, c),
                     tables.at(j).at(8 * c + i));
    }
    assert(mapped.c0 == project(v).c0 && mapped.c1 == project(v).c1);
    assert((mapped.c0 == 0 && mapped.c1 == 0) == isZ(v));
    return v;
  };
  if (honest) {
    assert(isZ(residual(claim, true)) == clearMode);
    // Export one verifier statement and its separate synthetic witness.
    if (const char *path = std::getenv("PSC_DOOR"); path && clearMode && eq && d == 2) {
      V coeff(64, eZ());
      for (const auto &t : claim.terms) {
        auto j = std::find(owners.begin(), owners.end(), Owner{t.born, t.array}) -
                 owners.begin();
        for (size_t c = 0; c < 4; c++)
          for (size_t i = 0; i < 8; i++)
            coeff.at(j * 32 + c * 8 + i) +=
                t.scale * at(t.on_rows, i) * at(t.on_columns, c);
      }
      std::ofstream statement(path), witness(string(path) + ".witness");
      auto emit = [](std::ofstream &out, Ex v) {
        out << v.c[0].v << ' ' << v.c[1].v << ' ' << v.c[2].v << '\n';
      };
      emit(statement, claim.target);
      for (size_t i = 0; i < 64; i++) {
        emit(statement, coeff[i]);
        emit(witness, tables.at(i / 32).at(i % 32));
      }
      assert(statement.flush() && witness.flush());
    }
    auto wrong = claim;
    wrong.terms[0].born ^= 1;
    assert(!isZ(residual(wrong, false)));
    wrong = claim;
    wrong.terms.pop_back();
    assert(!isZ(residual(wrong, false)));
    wrong = claim;
    wrong.target += eO();
    assert(!isZ(residual(wrong, false)));
    auto reject = [&](HFork broken) {
      V ls;
      Ex constant;
      try {
        broken.settle(ls, constant, slot);
      } catch (const std::runtime_error &) {
        return true;
      }
      return false;
    };
    F.gotF[0] = 0;
    assert(reject(F));
    F.gotF[0] = 1;
    F.owe("missing");
    assert(reject(F));
  }
  return isZ(residual(claim, false));
}
