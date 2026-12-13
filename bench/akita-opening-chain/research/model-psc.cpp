#include <cassert>
// Local replay only. Bind the Akita transcript and both projected vectors
// before using FlashProve's native cubic PSC prover and verifier.
#include "engine/sumcheck_cpu.h"
#define main upstream_test_main
#include "iop/tests/psc_chain_test.cpp"
#undef main
#include <iostream>
using Vec = std::vector<E>;
static SumClaim<E> model_claim(size_t n, E target) {
  SumClaim<E> c;
  for (; n > 1; n >>= 1)
    c.vars.push_back(Weight<E>::plain(3));
  c.target = target;
  return c;
}
static bool decide(VerifierRounds &ch, const TreeBound &b, Notes *) {
  const Vec &x = ch.get(b.leaves), &y = ch.get(b.row);
  auto c = model_claim(x.size(), ch.get(b.root));
  auto s = product_of_two();
  size_t n = psc_masks(c, s);
  MaskLedger ledger(SendAccess::make(0, 0, n));
  PscOutput<E> o;
  if (!psc_verify(ch, std::move(c), s, ledger.take(n), o))
    return false;
  return o.row_target == E::zero() && o.ends.size() == 2 &&
         mle_at(x, o.ends[0].point) == o.ends[0].value &&
         mle_at(y, o.ends[1].point) == o.ends[1].value;
}
static Digest session;
static TreeBound bind_model(Binder &b, const TreeInputs &i) {
  return {b.configuration(session), b.statement("dot", i.root),
          b.statement("left", i.leaves), b.statement("right", i.row)};
}
int main() {
  static_assert(sizeof(E) == 24);
  auto read = [](void *a, size_t n) {
    if (!std::cin.read((char *)a, n))
      std::abort();
  };
  size_t n;
  TreeInputs i;
  read(&session, 32);
  read(&n, 8);
  read(&i.root, 24);
  assert(n > 0 && n <= (1 << 22) && !(n & (n - 1)));
  for (auto a : {&i.leaves, &i.row}) {
    a->resize(n);
    read(a->data(), 24 * n);
  }
  auto c = model_claim(n, i.root);
  auto s = product_of_two();
  Plan plan(setting());
  plan_psc(plan, "model projection", psc_size(c, s));
  auto planned = plan.finish();
  Binder b(7, planned);
  auto bound = bind_model(b, i);
  Writer w;
  ProverRounds ch(b, Digest{}, w);
  c.target = ch.get(bound.root);
  SumcheckCpu<E> cpu(s, c.vars, {ch.get(bound.leaves), ch.get(bound.row)});
  size_t m = psc_masks(c, s);
  MaskLedger ledger(SendAccess::make(0, 0, m));
  Vec zeros(m, E::zero());
  psc_prove(ch, std::move(c), s, cpu, ledger.take(m), mask_row(zeros));
  ch.finish();
  auto proof = w.bytes();
  if (!verdict(planned, i, bind_model, decide, proof).empty())
    return 3;
  i.root += E::one();
  assert(!verdict(planned, i, bind_model, decide, proof).empty());
  i.root -= E::one();
  for (size_t j = 0; j < proof.size(); j += 24) {
    proof[j] ^= 1;
    assert(!verdict(planned, i, bind_model, decide, proof).empty());
    proof[j] ^= 1;
  }
  std::cout.write((char *)proof.data(), proof.size());
}
