// Only the terminal interface of a request, with FlashProve's toy codes and
// synthetic member rows. No shared LIN, no folded weight row or Omega. The
// direct model check is a small-instance oracle.
#define BLK_PLANS_BY_HAND_FOR_A_TEST
#define BLK_TESTED_TABLE_FOR_A_TEST
#include "iop/tests/member_world.h"
#include <cassert>
using namespace blk;

struct End {
  LinWorld world;
  OracleNotice filler;
  size_t count;
  std::vector<IoppStage> stages;
  explicit End(const LinCase &t, size_t j)
      : world(member_world(t, j)), count(j) {
    const auto &s = world.S;
    // FOLD requires at least one main row. Its values have coefficient zero in
    // Eval.
    filler = OracleNotice{s.w, 1};
    filler.shape.main_rows = 1;
    stages = lin_stages(world.codes, s.w.code, s.own_mask_code,
                        {world.input.shape, filler.shape}, t.draws);
    Plan p = toy_empty_plan();
    lin_plan_send(p, world.codes, {world.input, filler});
    p.send_scalars("pending targets", j);
    plan_member_rows(p, "member rows", j, s.k_col());
    p.send_scalars("clear vector", size_t(1) << s.k_col());
    toy_plan_iopp(p, world.codes, stages, t.draws, s.choice, false, 3);
    lin_plan_seal(p);
    world.first = p;
  }
  GroupId residual(Statement &st, OracleId id, const LinClaim &claim,
                   const std::vector<E> &w) const {
    const auto &s = world.S;
    Row r;
    r.name = "Eval after exposing W";
    r.units = claim.masks;
    for (auto &m : r.units)
      assert(m.part == Part::MASK && m.oracle == id);
    r.target = claim.target -
               mle_eval(w.data(), w.size(), claim.psi.data(), s.k_col());
    GroupId g = st.new_group("bound masks", s.w.code, s.own_mask_code);
    st.join(g, id);
    st.join(g, id + 1);
    st.add_row(g, std::move(r));
    return g;
  }
  struct Packet {
    std::vector<u8> bytes;
    Digest seal;
    size_t pos;
  };
  Packet prove(const IndexName &name, const LinMatrix &M, unsigned c,
               bool shifted = false) const {
    Writer wire;
    EngineCpu cpu;
    TestCoins coins(71 + c);
    const auto &S = world.S;
    Binder b(21, world.first);
    auto x = member_bind_first(b, world, name, 31, c, count).lin;
    ProverRounds ch(b, toy_random_bytes(141 + c), wire);
    ProverContext P(x.lin.codes, ch, cpu, coins);
    std::vector<OracleDraft> drafts;
    drafts.push_back(lin_draft(P, ch.get(x.input).shape, false,
                               ch.get(x.input).leaf_class, {}));
    drafts.push_back(lin_draft(P, filler.shape, false, filler.leaf_class, {}));
    OracleId id = send_prove(P, std::move(drafts))[0];
    std::vector<TensorRow> rows;
    std::vector<std::vector<Tensor>> g;
    for (size_t j = 0; j < count; j++) {
      auto row = member_row_form(S, 31, c, j);
      g.push_back(row.g);
      LinClaim f;
      f.g = row.g;
      auto v = lin_w(S, f, M);
      auto slot = P.st.masks(id).take();
      row.target = mle_eval(v.data(), v.size(), row.psi.data(), S.k_col()) +
                   P.mask_value(slot);
      ch.send(row.target);
      row.masks.push_back({std::move(slot), E::one()});
      rows.push_back(std::move(row));
    }
    member_rows_fit(P.st, S, id, rows);
    HeavyCpu heavy(S, M);
    heavy.begin(g);
    std::vector<E> weights{E::one()};
    TensorRow row;
    if (count == 1)
      row = std::move(rows[0]);
    else
      row = batt_prove(
          ch, std::move(rows), P.st.masks(id),
          [&](u32 o, u32 i) { return P.behind[o].mask.entry(i); },
          [&](const auto &s, const auto &vars, const auto &chi,
              const auto &psi) { return heavy.sumcheck(s, vars, chi, psi); },
          &weights);
    auto claim = member_claim(std::move(row));
    auto w = heavy.combine(weights);
    assert(w == lin_w(S, claim, M));
    if (shifted) {
      // A false vector with exactly the right MLE at psi passes the residual by
      // itself.
      auto chi = Tensor::eq(claim.psi.data(), S.k_col());
      size_t j = 0;
      while (j < w.size() && chi.at(j) == E::zero())
        j++;
      assert(j < w.size());
      size_t i = j ^ 1;
      w[i] += chi.at(j);
      w[j] = w[j] - chi.at(i);
    }
    size_t pos = wire.size();
    for (const auto &v : w)
      ch.send(v);
    auto gid = residual(P.st, id, claim, w);
    iopp_prove(P, gid, stages, S.choice);
    Sealed sealed;
    assert(ch.seal(R_SEAL, sealed));
    ch.finish();
    P.st.require_all_tested();
    return {wire.bytes(), sealed.digest(), pos};
  }
  bool verify(const IndexName &name, const LinMatrix &M, unsigned c,
              const Packet &packet, bool direct = true, int tweak = 0) const {
    Reader bytes(packet.bytes.data(), packet.bytes.size());
    Binder b(21, world.first);
    auto x = member_bind_first(b, world, name, 31, c, count).lin;
    VerifierSession session;
    VerifierRounds ch(b, bytes, session);
    VerifierContext V(x.lin.codes, ch);
    const auto &S = ch.get(x.lin.shape);
    std::vector<OracleId> ids;
    if (!send_verify(V, std::vector<OracleNotice>{ch.get(x.input), filler},
                     ids))
      return false;
    std::vector<TensorRow> rows;
    for (size_t j = 0; j < count; j++) {
      auto row = member_row_form(S, ch.get(x.seed), ch.get(x.request), j);
      if (!ch.recv(row.target))
        return false;
      row.masks.push_back({V.st.masks(ids[0]).take(), E::one()});
      rows.push_back(std::move(row));
    }
    member_rows_fit(V.st, S, ids[0], rows);
    TensorRow combined;
    if (count == 1)
      combined = std::move(rows[0]);
    else if (!batt_verify(ch, std::move(rows), V.st.masks(ids[0]), combined))
      return false;
    auto claim = member_claim(std::move(combined));
    std::vector<E> w(size_t(1) << S.k_col());
    for (auto &e : w)
      if (!ch.recv(e))
        return false;
    if (tweak == 1)
      claim.target += E::one();
    if (tweak == 2)
      claim.masks.at(0).coeff += E::one();
    auto gid = residual(V.st, ids[0], claim, w);
    if (!iopp_verify(V, gid, stages, S.choice))
      return false;
    Sealed seal;
    if (!ch.seal(R_SEAL, seal) || !ch.finish() || !session.accepted() ||
        !(seal.digest() == packet.seal))
      return false;
    V.st.require_all_tested();
    return !direct || w == lin_w(S, claim, M);
  }
};
int main() {
  int total = 0;
  for (auto t : MEMBER_CASES)
    for (size_t j : {1u, 3u, 13u}) {
      if (j == 13)
        t.index_mask_rows = 4;
      End test(t, j);
      const auto &s = test.world.S;
      auto M = lin_matrix(s, 11), other = lin_matrix(s, 12);
      TestCoins coins(21);
      IndexCpu index(s.fold.index, lin_table_rows(s, M), coins);
      auto key = index.key();
      IndexName name{key.commitment(), key.rec};
      for (unsigned c = 0; c < t.requests; c++) {
        auto p = test.prove(name, M, c);
        assert(test.verify(name, M, c, p));
        for (auto pos : {size_t(0), p.pos, p.bytes.size() - 1}) {
          auto q = p;
          q.bytes[pos] ^= 1;
          assert(!test.verify(name, M, c, q));
        }
        auto q = p;
        q.bytes.push_back(0);
        assert(!test.verify(name, M, c, q));
        q = p;
        q.bytes.pop_back();
        assert(!test.verify(name, M, c, q));
        assert(!test.verify(name, other, c, p));
        assert(!test.verify(name, M, c + 1, p));
        for (int tweak : {1, 2})
          assert(!test.verify(name, M, c, p, true, tweak));
        auto shifted = test.prove(name, M, c, true);
        assert(test.verify(name, M, c, shifted, false) &&
               !test.verify(name, M, c, shifted, true));
        total++;
      }
    }
  printf("public member boundary toy requests=%d pending=1,3,13 verified=%d "
         "negative_controls=%d "
         "equal_eval_vectors_passing_mask_only=%d rejected_with_model=%d\n",
         total, total, 9 * total, total, total);
}
