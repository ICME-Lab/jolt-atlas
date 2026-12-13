// Replay the public verifier's *actual* folded g, point and 50 mask
// coefficients on a different, synthetic model. The target and the first seal
// necessarily change. Test the five-stage W group separately from the CUDA
// packet fixture.
#include "sampled-projection.h"

#include "frame/lin_frame.h"
#include <future>
#include <map>

struct Full : Projection {
  LinCase t{"public g", 11,   7,    m,  0, 1, 64,    4,     2, 131072,
            2048,       2048, true, 24, 5, 3, false, false, 32};
  LinWorld w = lin_world(t, TableTest::LATER);
  IndexName fixture;
  Values psi = Values(18), lambda = Values(3, E::zero()),
         W = Values(C, E::zero());
  std::map<u64, E> masks;
  std::shared_ptr<Values> g = std::make_shared<Values>(M, E::zero());
  Vec cycle = Vec(4 * C);
  explicit Full(bool packet) {
    fixture.commitment = read_bytes("input-id");
    std::ifstream f("weights", std::ios::binary);
    auto get = [&](auto &x) { assert(f.read((char *)&x, sizeof x)); };
    for (auto &v : psi)
      get(v);
    for (int i = 0; i < 50; i++) {
      u64 idx;
      E coeff;
      get(idx);
      get(coeff);
      assert(masks.emplace(idx, coeff).second);
    }
    assert(f.read((char *)g->data(), m * sizeof(E)));
    assert(f.peek() == EOF);
    plan();
    for (int h = 0; h < 3; h++)
      lambda[h].c[h] = from_u64(1);
    if (packet) {
      auto b = read_bytes("columns");
      auto y = read_bytes("targets");
      assert(b.size() == 199 * 4 && y.size() == 199 * 24);
      ids.resize(199);
      expected.resize(199);
      memcpy(ids.data(), b.data(), b.size());
      memcpy(expected.data(), y.data(), y.size());
      // Only the public coefficients and this request's opening points are
      // used.
      std::ifstream left("left", std::ios::binary);
      for (int rep = 0; rep < 2; rep++) {
        Ext alpha[18], pt[29], last;
        get_left(left, alpha);
        get_left(left, pt);
        get_left(left, last);
        Ext actual{};
        for (int i = 0; i < m; i++) {
          Ext v{};
          for (int h = 0; h < 3; h++) {
            auto x = (*g)[i].c[h].v;
            for (int j = 0; j < 6; j++, x >>= 11)
              v = v + scale(alpha[h * 6 + j], x & 2047);
          }
          actual = actual + v * eq_weight(i, &pt[1], 21);
        }
        assert(actual.c0 == last.c0 && actual.c1 == last.c1);
      }
      assert(left.peek() == EOF);
      return;
    }
    std::ifstream c("cycles", std::ios::binary);
    assert(c.read((char *)cycle.data(), 8 * cycle.size()));
    Vec a(cycle.begin(), cycle.begin() + C);
    ntt(a, false);
    for (int h = 0; h < 3; h++) {
      Vec v(C);
      for (int i = 0; i < m; i++) {
        auto &x = v[(-i) & (C - 1)];
        x = addG(x, (*g)[i].c[h].v);
      }
      ntt(v, false);
      for (int i = 0; i < C; i++)
        v[i] = mulG(v[i], a[i]);
      ntt(v, true);
      for (int i = 0; i < C; i++)
        W[i].c[h] = from_u64(v[i]);
    }
  }
  template <class X> static void get_left(std::ifstream &f, X &x) {
    assert(f.read((char *)&x, sizeof x));
  }
  void check_probes() {
    auto b = read_bytes("columns");
    assert(b.size() == 199 * 4);
    ids.resize(199);
    memcpy(ids.data(), b.data(), b.size());
    expected.assign(ids.size(), E::zero());
    Vec all(4608);
    auto check = [&](int h) {
      Vec v(C);
      for (int i = 0; i < C; i++)
        v[i] = W[i].c[h].v;
      auto direct = extend(v);
      u sum = 0;
      for (int i = 0; i < m; i++)
        sum = addG(sum, (*g)[i].c[h].v);
      for (unsigned slot = 0; slot < ids.size(); slot++) {
        unsigned j = ids[slot];
        bool sys = slot < 142;
        assert(sys ? j < C : (2 * C <= j && j < 2 * C + 147364));
        u part[6][2] = {};
        for (int i = 0; i < m; i++) {
          u word = cycle[j / C * C + ((j + i) & (C - 1))];
          if (sys)
            word = word + offset - (word > 2139062143 ? gold : 0);
          const u x = (*g)[i].c[h].v;
          for (int d = 0; d < 6; d++) {
            u digit = (x >> (11 * d)) & 2047;
            part[d][0] += digit * uint32_t(word);
            part[d][1] += digit * (word >> 32);
          }
        }
        u y = 0;
        for (int d = 5; d >= 0; d--) {
          assert(part[d][0] <= bound && part[d][1] <= bound);
          auto p = (6 * h + d) * 256 + (sys ? slot : 142 + 2 * (slot - 142));
          all[p] = part[d][0];
          if (!sys)
            all[p + 1] = part[d][1];
          y = addG(mulG(y, 2048),
                   addG(part[d][0], mulG(part[d][1], u(1) << 32)));
        }
        if (sys)
          y = addG(y, mulG(gold - offset, sum));
        assert(y == direct[j]);
        expected[slot].c[h] = from_u64(y);
      }
    };
    auto a = std::async(std::launch::async, check, 0);
    auto d = std::async(std::launch::async, check, 1);
    check(2);
    a.get();
    d.get();
    std::ofstream out("reference", std::ios::binary);
    assert(out.write((char *)all.data(), 8 * all.size()));
    std::cout << "published forms checked 199 x 3 coordinates against full "
                 "cyclic interpolation\n";
  }
  void plan() {
    auto &s = w.S;
    std::ifstream params("parameters");
    Setting set = setting_goldilocks();
    GroupLine line;
    size_t n;
    assert(params >> set.target >> set.samples >> set.salt_bytes >>
           s.w_rows_high >> s.choice.masks_ride >> line.log_n >> line.log_ell >>
           line.mask_log_n >> line.mask_log_ell >> n);
    line.stages.resize(n);
    for (auto &l : line.stages)
      assert(params >> l.k >> l.h >> l.log_n >> l.mask_log_n);
    for (auto &v : set.work)
      for (auto &b : v)
        assert(params >> b);
    constexpr auto scope = Scope::REQUEST;
    TestSizes test;
    test.group = shape_of("own", line, 1, true);
    test.group.h = 1;
    GroupLoad load;
    load.cube_bits = stage_cube_bits(test.group);
    load.messages = 2;
    load.batched_rows = 4;
    std::string why;
    assert(solve_group(set, scope, load, [](u64 x) { return x; }, test, why));
    assert(solve_test(set, scope, line, test, why));
    assert(test.stages.size() == 5 && test.t == 55);
    s.test_own = iopp_stages(test.stages, w.codes);
    s.masks_ahead = true;
    // Omega is a descriptor required by LinShape. No Omega message is sent.
    s.w.code = s.omega.code = s.test_own.front().code;
    s.w.main_rows = 1;
    s.w.mask_rows = w.input.shape.mask_rows = 1;
    s.w.mask_code = s.own_mask_code = w.input.shape.mask_code =
        s.test_own.front().mask_code;
    assert(!lin_fault(w.codes, s) &&
           !iopp_fault(w.codes, s.test_own, set.samples));
    auto trees = tree_sizes(w.codes, {w.input});
    for (auto t : tree_sizes(w.codes, lin_message_w(s)))
      trees.push_back(t);
    assert(trees.size() == 2);
    Plan first = toy_empty_plan();
    lin_plan_send(first, w.codes, {w.input});
    first.send_scalars("masked Eval", 1);
    lin_plan_send(first, w.codes, lin_message_w(s));
    lin_plan_seal(first);
    w.first = first;
    Plan second(set);
    second.begin_scope(scope);
    plan_chain_start(second, "test", true);
    second
        .close(R_LIN_ZETA, RoundKind::ALGEBRAIC, ErrorKind::FIELD,
               field_error(set, 1), Priced::THE_ROUND_ITSELF)
        .draw_E = 199;
    plan_iopp(second, "own", test.stages, trees, 4, 0, s.choice.masks_ride);
    w.second = second;
    assert(w.second->holds());
    for (auto &r : w.second->rounds_)
      if (r.draw_positions) {
        unsigned pos, work;
        assert(params >> pos >> work);
        assert(pos == r.draw_positions && work == r.work_bits);
      }
  }
  LinClaim claim(Statement &st, OracleId id, ProverContext *p) const {
    LinClaim q;
    q.psi = psi;
    Tensor term;
    term.push_dense(21);
    term.set_values(g, 0);
    q.g.push_back(std::move(term));
    if (p)
      q.target = mle_eval(W.data(), C, q.psi.data(), 18);
    for (size_t j = 0; j < masks.size(); j++) {
      auto slot = st.masks(id).take();
      auto coeff = masks.at(slot.index());
      if (p)
        q.target += coeff * p->mask_value(slot);
      q.add_mask(std::move(slot), coeff);
    }
    return q;
  }
  void prove(bool again) {
    EngineCpu engine;
    TestCoins coins(235);
    Binder b(1, w.first);
    auto x = lin_bind_first(b, w, fixture, 39, 0);
    Writer one;
    ProverRounds ch(b, toy_random_bytes(100), one);
    ProverContext p(x.lin.codes, ch, engine, coins);
    std::vector<OracleDraft> a;
    a.push_back(lin_draft(p, w.input.shape, false, w.input.leaf_class, {}));
    auto mask = send_prove(p, std::move(a))[0];
    auto r = claim(p.st, mask, &p);
    ch.send(r.target);
    auto first = lin_first_prove_on_shape(p, w.S, std::move(r), W);
    Sealed seal;
    assert(ch.seal(R_SEAL, seal));
    ch.finish();
    Bytes digest(32);
    digest_to_bytes(seal.digest(), digest.data());
    if (!again) {
      save("first", one.bytes());
      save("digest", digest);
      return;
    }
    assert(read_bytes("digest") == digest &&
           read_bytes("first") == one.bytes());
    check_probes();
    Binder second(LIN_LABEL_SECOND, w.second);
    bind(w, second, seal);
    Writer out;
    ProverRounds next(second, toy_random_bytes(101), out);
    auto H = lin_go_on(std::move(p), next);
    project(w, lambda, H.st, first, next, false);
    iopp_prove(H, first.own, w.S.test_own, w.S.choice, std::move(first.mask));
    next.finish();
    H.st.require_all_tested();
    save("second", out.bytes());
    auto cap = w.second->size_of(0).bytes;
    std::cout << "stages=" << w.S.test_own.size()
              << " masked_terms=" << masks.size()
              << " first=" << one.bytes().size()
              << " own=" << out.bytes().size() << " own_cap=" << cap
              << " positions/work";
    for (auto &r : w.second->rounds_)
      if (r.draw_positions)
        std::cout << " " << r.draw_positions << "/" << r.work_bits;
    std::cout << std::endl;
    assert(out.bytes().size() <= cap);
  }
  bool verify(int edit) const {
    auto one = read_bytes("first"), two = read_bytes("second");
    if (edit == 1)
      one.back() ^= 1;
    if (edit == 2)
      two.back() ^= 1;
    Reader in(one.data(), one.size());
    Binder b(1, w.first);
    auto x = lin_bind_first(b, w, fixture, 39, 0);
    VerifierSession sess;
    VerifierRounds ch(b, in, sess);
    VerifierContext v(x.lin.codes, ch);
    std::vector<OracleId> inputs;
    if (!send_verify(v, std::vector<OracleNotice>{ch.get(x.input)}, inputs))
      return false;
    auto q = claim(v.st, inputs[0], nullptr);
    if (!ch.recv(q.target))
      return false;
    if (edit == 3)
      q.masks[0].coeff += E::one();
    if (edit == 4)
      q.psi[0] += E::one();
    LinFirst first;
    if (!lin_first_verify_on_shape(v, w.S, std::move(q), first))
      return false;
    Sealed seal;
    if (!ch.seal(R_SEAL, seal) || !ch.finish())
      return false;
    Bytes digest(32);
    digest_to_bytes(seal.digest(), digest.data());
    if (digest != read_bytes("digest"))
      return false;
    Binder second(LIN_LABEL_SECOND, w.second);
    bind(w, second, seal);
    Reader tail(two.data(), two.size());
    VerifierRounds next(second, tail, sess);
    auto H = lin_go_on(std::move(v), next);
    project(w, lambda, H.st, first, next, edit == 5);
    if (!iopp_verify(H, first.own, w.S.test_own, w.S.choice,
                     std::move(first.mask)) ||
        !next.finish())
      return false;
    H.st.require_all_tested();
    return sess.accepted();
  }
};
int main(int argc, char **argv) {
  bool packet = argc == 2 && std::string(argv[1]) == "packet";
  Full t(packet);
  if (argc == 1) {
    t.prove(false);
    return 0;
  }
  if (!packet)
    t.prove(true);
  assert(t.verify(0));
  for (int edit = 1; edit <= 5; edit++)
    assert(!t.verify(edit));
  t.expected[0] += E::one();
  assert(!t.verify(0));
  std::cout << "verified detached W, rejected first, own, mask, Eval point, "
               "projection and target edits\n";
}
