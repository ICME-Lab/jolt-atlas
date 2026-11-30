#include <metal_stdlib>
using namespace metal;

using F = uint4;
constant ulong C = 0xffffa7f7ul;
constant F ONE = F(1, 0, 0, 0);

inline F add(F a, F b) {
  F result;
  ulong carry = 0;
  for (uint j = 0; j < 4; ++j) {
    carry += ulong(a[j]) + b[j];
    result[j] = uint(carry);
    carry >>= 32;
  }
  if (carry) {
    carry = C;
    for (uint j = 0; j < 4; ++j) {
      carry += result[j];
      result[j] = uint(carry);
      carry >>= 32;
    }
  }
  if (result.w == 0xffffffffu && result.z == 0xffffffffu && result.y == 0xffffffffu &&
      result.x >= 0x5809u)
    return F(result.x - 0x5809u, 0, 0, 0);
  return result;
}

inline F sub(F a, F b) {
  ulong borrow = 0;
  for (uint j = 0; j < 4; ++j) {
    ulong x = ulong(a[j]) - b[j] - borrow;
    a[j] = uint(x);
    borrow = x >> 63;
  }
  if (borrow) {
    borrow = C;
    for (uint j = 0; j < 4; ++j) {
      ulong x = ulong(a[j]) - borrow;
      a[j] = uint(x);
      borrow = x >> 63;
    }
  }
  return a;
}
inline F integer(int x) {
  return x < 0 ? sub(F(0), F(0u - uint(x), 0, 0, 0)) : F(uint(x), 0, 0, 0);
}
inline F mul(F a, F b) {
  uint p[8] = {};
  for (uint i = 0; i < 4; ++i) {
    ulong carry = 0;
    for (uint j = 0; j < 4; ++j) {
      ulong x = ulong(a[i]) * b[j] + p[i + j] + carry;
      p[i + j] = uint(x);
      carry = x >> 32;
    }
    p[i + 4] = uint(carry);
  }
  F x = F(0);
  for (int i = 7; i >= 0; --i) {
    ulong folded = ulong(x.w) * C;
    x = add(F(p[i], x.x, x.y, x.z), F(uint(folded), uint(folded >> 32), 0, 0));
  }
  return x;
}
inline F lerp(F a, F b, F r) { return add(a, mul(r, sub(b, a))); }

struct Plan {
  uint round, rounds, tokens, terms, groups;
};
#define IO                                                                                         \
  device const F *pub [[buffer(0)]], device const uint *inputs [[buffer(1)]],                      \
      device F *work [[buffer(2)]], device F *partials [[buffer(3)]],                              \
      device F *state [[buffer(4)]], device F *proof [[buffer(5)]],                                \
      device uint *status [[buffer(6)]], constant Plan &p [[buffer(7)]],                           \
      device F *equality [[buffer(8)]]

// SHAKE256 with a new invocation for each round. State stores a 256-bit
// digest, the running normalized claim, and the most recent challenge.
constant ulong RC[24] = {0x1ul,
                         0x8082ul,
                         0x800000000000808aul,
                         0x8000000080008000ul,
                         0x808bul,
                         0x80000001ul,
                         0x8000000080008081ul,
                         0x8000000000008009ul,
                         0x8aul,
                         0x88ul,
                         0x80008009ul,
                         0x8000000aul,
                         0x8000808bul,
                         0x800000000000008bul,
                         0x8000000000008089ul,
                         0x8000000000008003ul,
                         0x8000000000008002ul,
                         0x8000000000000080ul,
                         0x800aul,
                         0x800000008000000aul,
                         0x8000000080008081ul,
                         0x8000000000008080ul,
                         0x80000001ul,
                         0x8000000080008008ul};
constant uint ROT[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                         25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
inline ulong rol(ulong x, uint n) { return n ? (x << n) | (x >> (64 - n)) : x; }
inline void keccak(thread ulong *a) {
  for (uint r = 0; r < 24; ++r) {
    ulong c[5], b[25];
    for (uint x = 0; x < 5; ++x)
      c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (uint y = 0; y < 5; ++y)
      for (uint x = 0; x < 5; ++x) {
        uint i = x + 5 * y;
        b[y + 5 * ((2 * x + 3 * y) % 5)] =
            rol(a[i] ^ c[(x + 4) % 5] ^ rol(c[(x + 1) % 5], 1), ROT[i]);
      }
    for (uint y = 0; y < 5; ++y)
      for (uint x = 0; x < 5; ++x)
        a[x + 5 * y] = b[x + 5 * y] ^ ((~b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
    a[0] ^= RC[r];
  }
}
struct Shake {
  ulong a[25];
  uint pos;
  void word(ulong x) thread {
    a[pos++] ^= x;
    if (pos == 17) {
      keccak(a);
      pos = 0;
    }
  }
  void scalar(F x) thread {
    word(ulong(x.x) | (ulong(x.y) << 32));
    word(ulong(x.z) | (ulong(x.w) << 32));
  }
  void seal() thread {
    a[pos] ^= 0x1ful;
    a[16] ^= 1ul << 63;
    keccak(a);
  }
};
inline F pair_words(ulong low, ulong high) {
  return F(uint(low), uint(low >> 32), uint(high), uint(high >> 32));
}

kernel void begin_segment(IO) {
  Shake h = {};
  h.word(0x5141544c41535431ul);
  h.word((ulong(p.terms) << 32) | p.rounds);
  for (uint i = 0; i < 3 + p.rounds + p.terms; ++i)
    h.scalar(pub[i]);
  h.seal();
  state[0] = pair_words(h.a[0], h.a[1]);
  state[1] = pair_words(h.a[2], h.a[3]);
  state[2] = pub[2];
  state[3] = F(0);
}

inline F reduce(F v, threadgroup F *cache, uint lane) {
  for (uint offset = 16; offset > 0; offset >>= 1)
    v = add(v, simd_shuffle_down(v, offset));
  if (lane % 32 == 0)
    cache[lane / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  F result = F(0);
  if (lane == 0)
    for (uint i = 0; i < 4; ++i)
      result = add(result, cache[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return result;
}

inline uint table_size(uint bits) { return (1u << (bits / 2)) + (1u << ((bits + 1) / 2)); }
kernel void equality_tables(IO, uint i [[thread_position_in_grid]]) {
  uint offset = 0;
  for (uint bits = 0; bits < p.rounds; ++bits) {
    uint end = offset + table_size(bits);
    if (i < end) {
      uint at = i - offset, low = bits / 2, low_size = 1u << low;
      bool upper = at >= low_size;
      uint length = upper ? bits - low : low;
      uint start = upper ? p.rounds - bits : p.rounds - low;
      uint index = upper ? at - low_size : at;
      F weight = ONE;
      for (uint j = 0; j < length; ++j) {
        F r = pub[3 + start + j];
        weight = mul(weight, (index >> (length - 1 - j)) & 1 ? r : sub(ONE, r));
      }
      equality[i] = weight;
      return;
    }
    offset = end;
  }
}
kernel void coefficients(IO, uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint group [[threadgroup_position_in_grid]]) {
  uint half_size = p.tokens >> (p.round + 1);
  uint stride = p.tokens / 2, entries = p.tokens * p.terms;
  F q1 = F(0), q2 = F(0);
  if (i < half_size) {
    uint bits = p.rounds - p.round - 1, offset = 0;
    for (uint j = 0; j < bits; ++j)
      offset += table_size(j);
    uint low = bits / 2, low_size = 1u << low;
    F eq = mul(equality[offset + (i & (low_size - 1))], equality[offset + low_size + (i >> low)]);
    // Every lane owns four disjoint entries. The pending fold writes only
    // into entries that lane already consumed, so no second buffer is needed.
    for (uint term = 0; term < p.terms; ++term) {
      F low[2], high[2];
      for (uint side = 0; side < 2; ++side) {
        if (!p.round) {
          uint base = side * entries + term * p.tokens;
          low[side] = integer(int(inputs[base + i]));
          high[side] = integer(int(inputs[base + i + half_size]));
        } else {
          uint base = (side * p.terms + term) * stride;
          F r = state[3];
          if (p.round == 1) {
            uint input = side * entries + term * p.tokens;
            low[side] = lerp(integer(int(inputs[input + i])),
                             integer(int(inputs[input + i + 2 * half_size])), r);
            high[side] = lerp(integer(int(inputs[input + i + half_size])),
                              integer(int(inputs[input + i + 3 * half_size])), r);
          } else {
            low[side] = lerp(work[base + i], work[base + i + 2 * half_size], r);
            high[side] = lerp(work[base + i + half_size], work[base + i + 3 * half_size], r);
          }
          work[base + i] = low[side];
          work[base + i + half_size] = high[side];
        }
      }
      F dx = sub(high[0], low[0]), dy = sub(high[1], low[1]), scale = pub[3 + p.rounds + term];
      q1 = add(q1, mul(scale, add(mul(low[0], dy), mul(low[1], dx))));
      q2 = add(q2, mul(scale, mul(dx, dy)));
    }
    q1 = mul(q1, eq);
    q2 = mul(q2, eq);
  }
  threadgroup F cache[4];
  q1 = reduce(q1, cache, lane);
  q2 = reduce(q2, cache, lane);
  if (!lane) {
    partials[2 * group] = q1;
    partials[2 * group + 1] = q2;
  }
}

kernel void advance(IO, uint lane [[thread_index_in_threadgroup]]) {
  F q1 = F(0), q2 = F(0);
  for (uint j = lane; j < p.groups; j += 128) {
    q1 = add(q1, partials[2 * j]);
    q2 = add(q2, partials[2 * j + 1]);
  }
  threadgroup F cache[4];
  q1 = reduce(q1, cache, lane);
  q2 = reduce(q2, cache, lane);
  if (lane)
    return;
  proof[2 * p.round] = q1;
  proof[2 * p.round + 1] = q2;
  uint attempt = 0;
  F r;
  for (;;) {
    Shake h = {};
    h.word(0x5141544c41535432ul);
    h.scalar(state[0]);
    h.scalar(state[1]);
    h.word((ulong(attempt) << 32) | p.round);
    h.scalar(q1);
    h.scalar(q2);
    h.seal();
    r = pair_words(h.a[0], h.a[1]);
    if (!(h.a[1] == ~0ul && h.a[0] >= 0xffffffff00005809ul)) {
      state[0] = pair_words(h.a[2], h.a[3]);
      state[1] = pair_words(h.a[4], h.a[5]);
      break;
    }
    if (++attempt == 256) {
      *status = 2;
      return;
    }
  }
  F q0 = sub(state[2], mul(pub[3 + p.round], add(q1, q2)));
  state[2] = add(q0, mul(r, add(q1, mul(r, q2))));
  state[3] = r;
}

kernel void finish_segment(IO) {
  if (*status)
    return;
  F result = F(0);
  for (uint term = 0; term < p.terms; ++term) {
    F folded[2];
    for (uint side = 0; side < 2; ++side) {
      uint base = (side * p.terms + term) * p.tokens / 2;
      F lo = p.rounds == 1 ? integer(int(inputs[2 * base])) : work[base];
      F hi = p.rounds == 1 ? integer(int(inputs[2 * base + 1])) : work[base + 1];
      folded[side] = lerp(lo, hi, state[3]);
      proof[2 * (p.rounds + term) + side] = folded[side];
    }
    result = add(result, mul(pub[3 + p.rounds + term], mul(folded[0], folded[1])));
  }
  if (any(result != state[2]))
    *status = 1;
}

struct Wide {
  ulong low;
  long high;
};
inline Wide sum_wide(Wide a, Wide b) {
  ulong lo = a.low + b.low;
  return {lo, a.high + b.high + long(lo < a.low)};
}
inline ulong shuffle_word(ulong x, uint distance) {
  uint2 parts = simd_shuffle_down(uint2(uint(x), uint(x >> 32)), distance);
  return ulong(parts.x) | (ulong(parts.y) << 32);
}
struct Candidate {
  Wide score;
  uint token;
};
inline Candidate best(Candidate a, Candidate b) {
  if (b.token == ~0u)
    return a;
  if (a.token == ~0u || b.score.high > a.score.high ||
      (b.score.high == a.score.high &&
       (b.score.low > a.score.low || (b.score.low == a.score.low && b.token < a.token))))
    return b;
  return a;
}
inline Candidate none() { return {{0, 0}, ~0u}; }
inline Candidate simd_best(Candidate candidate) {
  for (uint i = 16; i > 0; i /= 2) {
    Candidate other = {
        {shuffle_word(candidate.score.low, i), long(shuffle_word(ulong(candidate.score.high), i))},
        simd_shuffle_down(candidate.token, i)};
    candidate = best(candidate, other);
  }
  return candidate;
}

struct Head {
  uint width, vocabulary, tiles, fraction;
};
kernel void vocabulary_tiles(device const int *hidden [[buffer(0)]],
                             device const int *weights [[buffer(1)]],
                             device uint *candidates [[buffer(2)]], constant Head &h [[buffer(4)]],
                             uint tile [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]]) {
  uint row = tile / h.tiles;
  uint begin = 32 * (tile % h.tiles);
  Candidate candidate = none();
  for (uint id = begin + simd; id < min(h.vocabulary, begin + 32); id += 4) {
    Wide score = {0, 0};
    for (uint j = lane; j < h.width; j += 32) {
      long product = long(hidden[row * h.width + j]) * weights[id * h.width + j];
      score = sum_wide(score, {ulong(product), product < 0 ? -1l : 0l});
    }
    for (uint d = 16; d > 0; d /= 2) {
      Wide other = {shuffle_word(score.low, d), long(shuffle_word(ulong(score.high), d))};
      score = sum_wide(score, other);
    }
    if (lane == 0) {
      if (h.fraction) {
        score.low = (score.low >> h.fraction) | (ulong(score.high) << (64 - h.fraction));
        score.high >>= h.fraction;
      }
      candidate = best(candidate, {score, id});
    }
  }
  threadgroup Candidate partial[4];
  if (!lane)
    partial[simd] = candidate;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane && !simd) {
    for (uint i = 1; i < 4; ++i)
      candidate = best(candidate, partial[i]);
    ulong lo = candidate.score.low, hi = ulong(candidate.score.high);
    device uint *out = candidates + 5 * tile;
    out[0] = uint(lo);
    out[1] = uint(lo >> 32);
    out[2] = uint(hi);
    out[3] = uint(hi >> 32);
    out[4] = candidate.token;
  }
}

kernel void greedy_tokens(device const uint *candidates [[buffer(2)]],
                          device uint *tokens [[buffer(3)]], constant Head &h [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  Candidate candidate = none();
  for (uint tile = 32 * simd + lane; tile < h.tiles; tile += 128) {
    device const uint *p = candidates + 5 * (row * h.tiles + tile);
    candidate =
        best(candidate,
             {{ulong(p[0]) | (ulong(p[1]) << 32), long(ulong(p[2]) | (ulong(p[3]) << 32))}, p[4]});
  }
  candidate = simd_best(candidate);
  threadgroup Candidate partial[4];
  if (!lane)
    partial[simd] = candidate;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane && !simd) {
    for (uint i = 1; i < 4; ++i)
      candidate = best(candidate, partial[i]);
    tokens[row] = candidate.token;
  }
}
