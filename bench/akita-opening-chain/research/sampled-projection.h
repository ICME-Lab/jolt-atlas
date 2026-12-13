#pragma once
#define BLK_PLANS_BY_HAND_FOR_A_TEST
#define BLK_TESTED_TABLE_FOR_A_TEST
#include "iop/tests/member_world.h"
#include "sampled-ntt.h"
#include <cassert>
#include <fstream>
#include <iostream>
using namespace blk;
using Bytes = std::vector<u8>;
using Values = std::vector<E>;
constexpr unsigned J = 13;
static Bytes read_bytes(const std::string &file) {
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  assert(in);
  Bytes data(in.tellg());
  in.seekg(0);
  assert(in.read((char *)data.data(), data.size()));
  return data;
}
static void save(const std::string &name, const Bytes &buf) {
  std::ofstream out(name, std::ios::binary);
  assert(out.write((const char *)buf.data(), buf.size()));
}
struct Projection {
  std::vector<uint32_t> ids;
  Values expected;
  void bind(const LinWorld &world, Binder &b, const Sealed &first) const {
    b.configuration(world.configuration);
    b.follows(first);
    IndexName query;
    query.commitment.resize(ids.size() * 4);
    memcpy(query.commitment.data(), ids.data(), query.commitment.size());
    query.record.y = expected;
    b.statement("selected columns and recomposed coordinate targets", query);
  }
  template <class Channel>
  void project(const LinWorld &world, const Values &lambda, Statement &st,
               LinFirst &first, Channel &ch, bool wrong) const {
    auto eta = lin_draw(ch, R_LIN_ZETA, ids.size());
    auto coeff = std::make_shared<Values>(C, E::zero());
    // Transpose the same interpolation map used to make the cyclic codebook.
    for (int h = 0; h < 3; h++) {
      Vec a(4 * C);
      for (size_t j = 0; j < ids.size(); j++) {
        assert(ids[j] < 4 * C);
        auto i = (ids[j] % C) * 4 + ids[j] / C;
        a[i] = addG(a[i], eta[j].c[h].v);
      }
      ntt(a, false);
      a.resize(C);
      ntt(a, true);
      for (int t = 0; t < C; t++)
        (*coeff)[t].c[h] = from_u64(a[t]);
    }
    Row row;
    row.name = "projection of sampled columns";
    row.target = E::zero();
    for (size_t j = 0; j < ids.size(); j++)
      for (int h = 0; h < 3; h++)
        row.target += eta[j] * lambda[h] * expected[j].c[h];
    if (wrong)
      row.target += E::one();
    Tensor term;
    term.push_dense(18);
    term.set_values(coeff, 0);
    const auto &s = world.S;
    auto lay = vector_lay(st.codes(), s.w, s.w_rows_high);
    row.add(first.w, Part::MAIN, lay.on_table(std::move(term)));
    st.add_row(first.own, std::move(row));
  }
};
