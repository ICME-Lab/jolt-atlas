// One actual FlashProve member over a full-length circulant model. The upstream
// claims, three-dimensional weight basis and proximity parameters are test
// data.
#include "sampled-projection.h"
struct Basis {
  std::shared_ptr<Values> v[3];
  explicit Basis(unsigned c) {
    for (unsigned h = 0; h < 3; h++) {
      v[h] = std::make_shared<Values>(M, E::zero());
      for (int i = 0; i < m; i++)
        (*v[h])[i] = E::from(from_u64(coefficient(c, h, i)));
    }
  }
  TensorRow pending(unsigned c, unsigned j) const {
    TestCoins coins(7000 + c * J + j);
    TensorRow row;
    for (int h = 0; h < 3; h++) {
      Tensor term;
      term.push_dense(21);
      term.set_values(v[h], 0);
      term.scalar = coins.e();
      row.g.push_back(std::move(term));
    }
    for (int t = 0; t < 18; t++)
      row.psi.push_back(coins.e());
    return row;
  }
  Values coordinates(const LinClaim &claim) const {
    Values result(3, E::zero());
    for (const auto &term : claim.g) {
      unsigned h = 0;
      while (h < 3 && term.values != v[h])
        ++h;
      assert(h < 3);
      result[h] += term.scalar;
    }
    return result;
  }
};

struct Heavy : MemberHeavy {
  std::vector<Values> vectors;
  explicit Heavy(unsigned c, const Basis &basis) {
    std::ifstream w("responses", std::ios::binary);
    Vec source(3 * 4 * C);
    w.seekg(8ull * c * source.size());
    assert(w.read((char *)source.data(), 8 * source.size()));
    for (unsigned j = 0; j < J; j++) {
      auto row = basis.pending(c, j);
      Values y(C, E::zero());
      for (int h = 0; h < 3; h++)
        for (int i = 0; i < C; i++)
          y[i] += row.g[h].scalar * from_u64(source[h * 4 * C + i]);
      vectors.push_back(std::move(y));
    }
  }
  void begin(const std::vector<std::vector<Tensor>> &g) override {
    assert(g.size() == J);
  }
  std::unique_ptr<SumcheckProver<E>>
  sumcheck(const Summand<E> &s, const std::vector<Weight<E>> &vars,
           const Values &, const std::vector<Values> &) override {
    return std::make_unique<SumcheckCpu<E>>(s, vars, vectors);
  }
  Values combine(const Values &a) override {
    Values w(C, E::zero());
    for (size_t j = 0; j < a.size(); j++)
      for (int i = 0; i < C; i++)
        w[i] += a[j] * vectors[j][i];
    return w;
  }
};

struct Experiment : Projection {
  LinCase t{"cyclic member",
            11,
            7,
            m,
            0,
            1,
            64,
            4,
            2,
            131072,
            2048,
            2048,
            true,
            24,
            5,
            3,
            false,
            false,
            32};
  LinWorld world = member_world(t, J);
  unsigned c;
  Basis basis;
  std::string dir;
  IndexName model;
  explicit Experiment(unsigned req, const std::string &path, bool second)
      : c(req), basis(c), dir(path + "/") {
    model.commitment = read_bytes("model-id");
    auto &w = world;
    auto &s = w.S;
    assert(!s.own_split_needed() && s.k_col() == 18 && s.k_row() == 21);
    s.test_own = lin_stages(w.codes, s.w.code, s.own_mask_code,
                            {w.input.shape, s.w}, t.draws);
    if (second) {
      auto ind = read_bytes(dir + "indices");
      assert(ind.size() % 4 == 0);
      ids.resize(ind.size() / 4);
      memcpy(ids.data(), ind.data(), ind.size());
      auto values = read_bytes(dir + "targets");
      assert(values.size() == ids.size() * 24);
      expected.resize(ids.size());
      memcpy(expected.data(), values.data(), values.size());
      for (auto x : expected)
        for (auto y : x.c)
          assert(y.v < gold);
      Plan p = toy_empty_plan();
      p.close(R_LIN_ZETA, RoundKind::ALGEBRAIC, ErrorKind::FIELD, Bound((u64)0),
              Priced::NOTHING)
          .draw_E = ids.size();
      // Eval, random projection, and two mandatory out-of-domain samples.
      toy_plan_iopp(p, w.codes, s.test_own, t.draws, s.choice, false, 4);
      w.second = p;
    }
  }
  void prove(bool resume) const {
    EngineCpu engine;
    TestCoins coins(19 + c);
    Binder b(1, world.first);
    auto x = member_bind_first(b, world, model, 31, c, J).lin;
    Writer one;
    ProverRounds ch(b, toy_random_bytes(780 + c), one);
    ProverContext P(x.lin.codes, ch, engine, coins);
    std::vector<OracleDraft> drafts;
    drafts.push_back(lin_draft(P, ch.get(x.input).shape, false,
                               ch.get(x.input).leaf_class, {}));
    auto mask = send_prove(P, std::move(drafts))[0];
    Heavy heavy(c, basis);
    std::vector<TensorRow> rows;
    for (unsigned j = 0; j < J; j++) {
      auto r = basis.pending(c, j);
      auto slot = P.st.masks(mask).take();
      r.target = mle_eval(heavy.vectors[j].data(), C, r.psi.data(), 18) +
                 P.mask_value(slot);
      ch.send(r.target);
      r.masks.push_back({std::move(slot), E::one()});
      rows.push_back(std::move(r));
    }
    auto first = member_first_prove(P, x.lin, mask, std::move(rows), heavy);
    Sealed seal;
    assert(ch.seal(R_SEAL, seal));
    ch.finish();
    Bytes digest(32);
    digest_to_bytes(seal.digest(), digest.data());
    if (!resume) {
      save(dir + "first", one.bytes());
      save(dir + "digest", digest);
      return;
    }
    assert(one.bytes() == read_bytes(dir + "first") &&
           digest == read_bytes(dir + "digest"));
    Binder second(LIN_LABEL_SECOND, world.second);
    bind(world, second, seal);
    Writer out;
    ProverRounds next(second, toy_random_bytes(900 + c), out);
    auto H = lin_go_on(std::move(P), next);
    project(world, basis.coordinates(first.claim), H.st, first, next, false);
    iopp_prove(H, first.own, world.S.test_own, world.S.choice,
               std::move(first.mask));
    next.finish();
    H.st.require_all_tested();
    save(dir + "second", out.bytes());
  }
  bool verify(int fault = 0) const {
    auto one = read_bytes(dir + "first"), two = read_bytes(dir + "second");
    if (fault == 1)
      one[one.size() / 2] ^= 1;
    if (fault == 2)
      two.back() ^= 1;
    Reader in(one.data(), one.size());
    Binder b(1, world.first);
    auto x = member_bind_first(b, world, model, 31, c, J).lin;
    VerifierSession sess;
    VerifierRounds ch(b, in, sess);
    VerifierContext V(x.lin.codes, ch);
    std::vector<OracleId> inputs;
    if (!send_verify(V, std::vector<OracleNotice>{ch.get(x.input)}, inputs))
      return false;
    std::vector<TensorRow> rows;
    for (unsigned j = 0; j < J; j++) {
      auto r = basis.pending(c, j);
      if (!ch.recv(r.target))
        return false;
      r.masks.push_back({V.st.masks(inputs[0]).take(), E::one()});
      rows.push_back(std::move(r));
    }
    LinFirst first;
    if (!member_first_verify(V, x.lin, inputs[0], std::move(rows), first))
      return false;
    Sealed seal;
    if (!ch.seal(R_SEAL, seal) || !ch.finish())
      return false;
    Bytes digest(32);
    digest_to_bytes(seal.digest(), digest.data());
    if (digest != read_bytes(dir + "digest"))
      return false;
    Reader tail(two.data(), two.size());
    Binder second(LIN_LABEL_SECOND, world.second);
    bind(world, second, seal);
    VerifierRounds next(second, tail, sess);
    auto H = lin_go_on(std::move(V), next);
    project(world, basis.coordinates(first.claim), H.st, first, next,
            fault == 3);
    if (!iopp_verify(H, first.own, world.S.test_own, world.S.choice,
                     std::move(first.mask)))
      return false;
    if (!next.finish())
      return false;
    H.st.require_all_tested();
    return sess.accepted();
  }
};

int main(int argc, char **argv) {
  assert(argc == 4);
  std::string action = argv[1], dir = argv[2];
  Experiment test(std::stoul(argv[3]), dir, action != "first");
  if (action == "first") {
    test.prove(false);
    return 0;
  }
  if (action == "prove") {
    test.prove(true);
    return 0;
  }
  assert(action == "verify" && test.verify());
  int controls = 0;
  if (test.c == 0) {
    for (int fault : {1, 2, 3}) {
      assert(!test.verify(fault));
      ++controls;
    }
    test.expected.front() += E::one();
    assert(!test.verify());
    ++controls;
    test.expected.front() = test.expected.front() - E::one();
    std::swap(test.ids[0], test.ids[1]);
    assert(!test.verify());
    ++controls;
  }
  std::cout << "member=" << test.c << " verified pending=13 first="
            << read_bytes(dir + "/first").size()
            << " second=" << read_bytes(dir + "/second").size()
            << " edits_rejected=" << controls << "\n";
}
