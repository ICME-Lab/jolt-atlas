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

struct Ring {
  uint degree, rows, columns, batches, partitions, source_kind, cyclic;
};
inline uint product_mod(uint a, uint b, uint modulus) { return uint(ulong(a) * b % modulus); }
inline void fft(threadgroup uint *data, device const uint *roots, uint degree, uint p, uint lane) {
  for (uint half_width = 1; half_width < degree; half_width *= 2) {
    uint j = lane % half_width;
    uint left = 2 * (lane - j) + j;
    uint a = data[left];
    uint b = product_mod(data[left + half_width], roots[j * degree / (2 * half_width)], p);
    uint sum = a + b;
    data[left] = sum < p ? sum : sum - p;
    data[left + half_width] = a >= b ? a - b : a + p - b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
inline uint bit_reverse(uint i, uint degree) { return reverse_bits(i) >> (32 - ctz(degree)); }
inline uint scalar_mod(F x, uint p) {
  ulong v = x.w % p;
  for (int i = 2; i >= 0; --i)
    v = ((v << 32) | x[i]) % p;
  return uint(v);
}

kernel void transform_key(device const F *source [[buffer(0)]],
                          device const uint *table [[buffer(1)]],
                          device uint *transformed [[buffer(2)]], constant Ring &r [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  uint n = r.degree, rings = r.rows, prime = group / rings;
  device const uint *t = table + prime * (8 + 4 * n);
  threadgroup uint data[512];
  for (uint i = lane; i < n; i += n / 2) {
    uint x = bit_reverse(i, n);
    uint value = scalar_mod(source[(group % rings) * n + x], t[0]);
    data[i] = r.cyclic ? value : product_mod(value, t[8 + x], t[0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fft(data, t + 8 + n, n, t[0], lane);
  transformed[group * n + lane] = data[lane];
  transformed[group * n + lane + n / 2] = data[lane + n / 2];
}

inline uint read_byte(device const uint *source, uint i) {
  return (source[i / 4] >> (8 * (i % 4))) & 255u;
}
kernel void ring_products(device const uint *source [[buffer(0)]],
                          device const uint *table [[buffer(1)]],
                          device const uint *transformed [[buffer(2)]],
                          device uint *partial [[buffer(3)]], constant Ring &r [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  uint n = r.degree;
  uint part = group % r.partitions;
  uint b = (group / r.partitions) % r.batches;
  uint prime = group / (r.partitions * r.batches);
  device const uint *t = table + prime * (8 + 4 * n);
  threadgroup uint data[512];
  uint2 acc[8] = {};
  for (uint column = part * 16; column < min(part * 16 + 16, r.columns); ++column) {
    uint source_base = (b * r.columns + column) * n;
    for (uint i = lane; i < n; i += n / 2) {
      uint j = bit_reverse(i, n), index = source_base + j;
      int d = 0;
      if (r.source_kind >= 2) {
        uint depth = r.source_kind & 15u;
        uint basis = r.source_kind >> 4;
        basis = basis ? basis : 3;
        for (uint chunk = 0; chunk < 8; ++chunk)
          for (uint k = 0; k < depth; ++k) {
            uint offset = ((chunk * r.columns + column) * depth + k) * n + j;
            d += int(char(read_byte(source, offset))) * int(1u << (basis * k));
          }
      } else {
        d = r.source_kind ? int(read_byte(source, index / 16) == index % 16)
                          : int(char(read_byte(source, index)));
      }
      uint value = d < 0 ? t[0] - uint(-d) : uint(d);
      data[i] = r.cyclic ? value : product_mod(value, t[8 + j], t[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fft(data, t + 8 + n, n, t[0], lane);
    for (uint row = 0; row < r.rows; ++row) {
      uint key = ((prime * r.rows + row) * r.columns + column) * n + lane;
      acc[row].x = (acc[row].x + product_mod(data[lane], transformed[key], t[0])) % t[0];
      acc[row].y =
          (acc[row].y + product_mod(data[lane + n / 2], transformed[key + n / 2], t[0])) % t[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint row = 0; row < r.rows; ++row) {
    uint dst = ((prime * r.batches + b) * r.rows + row) * r.partitions + part;
    partial[dst * n + lane] = acc[row].x;
    partial[dst * n + lane + n / 2] = acc[row].y;
  }
}

// Mixed-radix digits identify the centered integer without a 180-bit
// intermediate. Half the odd CRT product has digits (p_i-1)/2.
inline F decode_crt(thread uint *digit, device const uint *table, uint stride) {
  for (uint i = 0; i < 6; ++i) {
    device const uint *t = table + i * stride;
    uint p = t[0];
    for (uint j = 0; j < i; ++j)
      digit[i] = product_mod((digit[i] + p - digit[j] % p) % p, t[2 + j], p);
  }
  bool negative = false;
  for (int i = 5; i >= 0; --i) {
    uint middle = table[i * stride] / 2;
    if (digit[i] != middle) {
      negative = digit[i] > middle;
      break;
    }
  }
  F out = F(0);
  for (int i = 5; i >= 0; --i) {
    uint p = table[i * stride];
    out = add(mul(out, F(p, 0, 0, 0)), F(negative ? p - 1 - digit[i] : digit[i], 0, 0, 0));
  }
  return negative ? sub(F(0), add(out, ONE)) : out;
}
kernel void ring_image(device const uint *partial [[buffer(0)]],
                       device const uint *table [[buffer(1)]], device F *output [[buffer(2)]],
                       constant Ring &r [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
  uint n = r.degree, stride = 8 + 4 * n;
  threadgroup uint data[512];
  uint a[6], b[6];
  for (uint prime = 0; prime < 6; ++prime) {
    device const uint *t = table + prime * stride;
    for (uint i = lane; i < n; i += n / 2) {
      uint j = bit_reverse(i, n);
      uint base = (prime * r.batches * r.rows + group) * r.partitions * n + j;
      ulong total = 0;
      for (uint part = 0; part < r.partitions; ++part)
        total += partial[base + part * n];
      data[i] = uint(total % t[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fft(data, t + 8 + 2 * n, n, t[0], lane);
    a[prime] = product_mod(data[lane], t[1], t[0]);
    b[prime] = product_mod(data[lane + n / 2], t[1], t[0]);
    if (!r.cyclic) {
      a[prime] = product_mod(a[prime], t[8 + 3 * n + lane], t[0]);
      b[prime] = product_mod(b[prime], t[8 + 3 * n + lane + n / 2], t[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  output[group * n + lane] = decode_crt(a, table, stride);
  output[group * n + lane + n / 2] = decode_crt(b, table, stride);
}

struct Outer {
  uint inner_degree, outer_degree, rows, blocks, polynomials, slices, depth, basis;
};
inline F carry_four(F value, ulong carry) {
  for (uint k = 0; k < 4; ++k) {
    carry += value[k];
    value[k] = uint(carry);
    carry >>= 32;
  }
  return value;
}
inline void write_balanced(device const F *source, device uint *dest,
                           uint stride, uint depth, uint basis) {
  F x[4];
  for (uint j = 0; j < 4; ++j) {
    x[j] = source[j];
    F half_p = F(0x80002c04u, ~0u, ~0u, 0x7fffffffu);
    for (int k = 3; k >= 0; --k)
      if (x[j][k] != half_p[k]) {
        if (x[j][k] > half_p[k])
          x[j] = carry_four(x[j], C);
        break;
      }
  }
  uint base = 1u << basis;
  for (uint k = 0; k < depth; ++k) {
    uint packed = 0;
    for (uint j = 0; j < 4; ++j) {
      uint lo = x[j].x & (base - 1);
      bool negative = lo >= base / 2;
      packed |= (negative ? lo + 256 - base : lo) << (8 * j);
      uint shift = 32 - basis;
      x[j] = F((x[j].x >> basis) | (x[j].y << shift), (x[j].y >> basis) | (x[j].z << shift),
               (x[j].z >> basis) | (x[j].w << shift), uint(int(x[j].w) >> basis));
      if (negative)
        x[j] = carry_four(x[j], 1);
    }
    dest[k * stride] = packed;
  }
}

kernel void outer_digits(device const F *inner [[buffer(0)]], device uint *digits [[buffer(1)]],
                         constant Outer &p [[buffer(4)]], uint word [[thread_position_in_grid]]) {
  uint blocks_per_slice = p.blocks / p.slices;
  uint block_width = p.rows * p.inner_degree;
  uint rings = block_width / p.outer_degree;
  uint coefficient = 4 * word % p.outer_degree;
  uint index = 4 * word / p.outer_degree;
  uint ring = index % rings;
  index /= rings;
  uint block = index % blocks_per_slice;
  index /= blocks_per_slice;
  uint poly = index % p.polynomials, slice = index / p.polynomials;
  if (slice >= p.slices)
    return;
  uint a = (poly * p.blocks + slice * blocks_per_slice + block) * block_width
           + ring * p.outer_degree + coefficient;
  uint out = word / (p.outer_degree / 4) * p.depth * (p.outer_degree / 4) + coefficient / 4;
  write_balanced(inner + a, digits + out, p.outer_degree / 4, p.depth, p.basis);
}
kernel void compression_digits(device const F *input [[buffer(0)]],
                               device uint *digits [[buffer(1)]],
                               constant uint &fields [[buffer(4)]],
                               uint word [[thread_position_in_grid]]) {
  if (word >= fields * 32)
    return;
  uint bit = 4 * word / fields, base = 4 * word % fields, result = 0;
  for (uint j = 0; j < 4; ++j) {
    F negative = sub(F(0), input[base + j]);
    if ((negative[bit / 32] >> (bit % 32)) & 1)
      result |= 255u << (8 * j);
  }
  digits[word] = result;
}

struct RootOpening {
  uint degree, positions, blocks, polynomials, coefficients;
};
inline F eq_axis(device const F *point, uint index, uint size) {
  F w = ONE;
  for (uint bit = 0; bit < ctz(size); ++bit) {
    F coordinate = point[bit];
    w = mul(w, (index >> bit) & 1u ? coordinate : sub(ONE, coordinate));
  }
  return w;
}
kernel void opening_partial(device const uint *packed [[buffer(0)]],
                            device const F *point [[buffer(1)]], device F *partial [[buffer(2)]],
                            constant RootOpening &p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= p.coefficients)
    return;
  uint coefficient = i % p.degree;
  uint block_address = i / p.degree;
  uint first = block_address * p.positions * p.degree + coefficient;
  F e = F(0);
  for (uint position = 0; position < p.positions; ++position) {
    uint index = first + position * p.degree;
    if (read_byte(packed, index / 16) == (index % 16))
      e = add(e, eq_axis(point + ctz(p.degree), position, p.positions));
  }
  partial[i] = e;
}
kernel void opening_value(device const F *partial [[buffer(0)]],
                          device const F *point [[buffer(1)]], device F *values [[buffer(2)]],
                          constant RootOpening &p [[buffer(4)]],
                          uint k [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  uint columns = p.blocks * p.degree;
  F value = F(0);
  for (uint i = lane; i < columns; i += 128) {
    F bc = eq_axis(point + ctz(p.degree) + ctz(p.positions), i / p.degree, p.blocks);
    F cc = eq_axis(point, i % p.degree, p.degree);
    value = add(value, mul(partial[k * columns + i], mul(bc, cc)));
  }
  threadgroup F cache[4];
  value = reduce(value, cache, lane);
  if (lane == 0)
    values[k] = value;
}

struct FoldRoot {
  uint degree, positions, blocks, polynomials, terms, depth;
};
kernel void fold_root_source(device const uint *addresses [[buffer(0)]],
                             device const int *challenge [[buffer(1)]],
                             device uint *response [[buffer(2)]],
                             device atomic_uint *overflow [[buffer(3)]],
                             constant FoldRoot &p [[buffer(4)]],
                             uint word [[thread_position_in_grid]]) {
  uint width = p.positions * p.degree, chunk = 4 * word / width;
  if (chunk >= 8)
    return;
  uint start = chunk * p.blocks / 8, end = (chunk + 1) * p.blocks / 8;
  uint position = (4 * word % width) / p.degree, coefficient = (4 * word) % p.degree;
  int values[4] = {};
  for (uint poly = 0; poly < p.polynomials; ++poly)
    for (uint b = start; b < end; ++b) {
      uint block = poly * p.blocks + b;
      uint base = (block * p.positions + position) * p.degree;
      for (uint t = 0; t < p.terms; ++t) {
        int item = challenge[block * p.terms + t], shift = abs(item) - 1, sign = item > 0 ? 1 : -1;
        for (uint j = 0; j < 4; ++j) {
          int src = int(coefficient + j) - shift;
          uint logical = base + uint(src < 0 ? src + int(p.degree) : src);
          if (read_byte(addresses, logical / 16) == (logical % 16))
            values[j] += src < 0 ? -sign : sign;
        }
      }
    }
  uint dest = ((chunk * p.positions + position) * p.depth * p.degree + coefficient) / 4;
  for (uint digit = 0; digit < p.depth; ++digit) {
    uint packed = 0;
    for (uint j = 0; j < 4; ++j) {
      uint bits = uint(values[j]) & 7;
      int d = bits < 4 ? int(bits) : int(bits) - 8;
      packed |= (uint(d) & 255u) << (8 * j);
      values[j] = (values[j] - d) / 8;
    }
    response[dest + digit * p.degree / 4] = packed;
  }
  if (values[0] || values[1] || values[2] || values[3])
    atomic_store_explicit(overflow, 1u, memory_order_relaxed);
}
kernel void packing_quotient(device const F *partials [[buffer(0)]],
                             device const int *challenge [[buffer(1)]],
                             device F *quotient [[buffer(2)]], constant FoldRoot &p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.degree)
    return;
  F q = F(0);
  for (uint block = 0; block < p.polynomials * p.blocks; ++block)
    for (uint t = 0; t < p.terms; ++t) {
      int item = challenge[block * p.terms + t];
      uint shift = uint(abs(item) - 1);
      if (shift <= i)
        continue;
      F coefficient = partials[block * p.degree + p.degree + i - shift];
      q = item > 0 ? add(q, coefficient) : sub(q, coefficient);
    }
  quotient[i] = q;
}

// Word-oriented v8 overwrite duplex. Its absorb convention differs from SHAKE.
struct Duplex {
  ulong words[25];
  uint absorbed, squeezed;
  void put(ulong value) thread {
    if (absorbed == 17) {
      keccak(words);
      absorbed = 0;
    }
    words[absorbed++] = value;
    squeezed = 17;
  }
  ulong take() thread {
    absorbed = 0;
    if (squeezed == 17) {
      keccak(words);
      squeezed = 0;
    }
    return words[squeezed++];
  }
};

inline uint find_work(thread Duplex &s, uint bits, uint lane, threadgroup uint *best) {
  if (!bits)
    return 0;
  uint end = 1u << (bits + 7), mask = (1u << bits) - 1;
  for (uint base = 0; base < end; base += 128) {
    uint nonce = base + lane;
    Duplex d = s;
    d.put(nonce);
    uint yes = uint(d.take()) & mask;
    uint ballot = uint(simd_vote::vote_t(simd_ballot(yes == 0)));
    if (lane % 32 == 0)
      best[lane / 32] = ballot ? nonce + ctz(ballot) : ~0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint selected = min(min(best[0], best[1]), min(best[2], best[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (selected != ~0u) {
      if (!lane) {
        s.put(selected);
        (void)s.take();
      }
      return selected;
    }
  }
  return ~0u;
}

struct Draw {
  uint public_words, polynomials, batch_work, fold_work, response, message_words;
};
kernel void native_fold_draw(device const ulong *input [[buffer(0)]],
                             device ulong *message [[buffer(1)]], device F *weights [[buffer(2)]],
                             device uint *control [[buffer(3)]], constant Draw &p [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]]) {
  Duplex s = {};
  s.squeezed = 17;
  for (uint i = 0; i < p.public_words; ++i)
    s.put(input[i]);

  threadgroup uint best[4], failed;
  uint batch_nonce = find_work(s, p.batch_work, lane, best);
  if (!lane) {
    uint accepted = 0;
    // One spare in q128 suffices for both admitted widths.
    for (uint i = 0; i <= p.polynomials; ++i) {
      ulong lo = s.take(), hi = s.take();
      if ((hi != ~0ul || lo < 0xffffffff00005809ul) && accepted < p.polynomials)
        weights[accepted++] = pair_words(lo, hi);
    }
    failed = batch_nonce == ~0u || accepted != p.polynomials;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (failed) {
    if (!lane)
      control[0] = 1;
    return;
  }
  threadgroup ulong next[25];
  threadgroup uint positions[2];
  if (!lane) {
    s.put(p.response);
    for (uint i = 0; i < 25; ++i)
      next[i] = s.words[i];
    positions[0] = s.absorbed;
    positions[1] = s.squeezed;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane) {
    for (uint i = 0; i < 25; ++i)
      s.words[i] = next[i];
    s.absorbed = positions[0];
    s.squeezed = positions[1];
  }
  uint fold_nonce = find_work(s, p.fold_work, lane, best);
  if (!lane) {
    control[0] = fold_nonce == ~0u ? 2u : 0u;
    control[1] = batch_nonce;
    control[2] = fold_nonce;
    for (uint i = 0; i < p.message_words; ++i)
      message[i] = s.take();
    for (uint i = 0; i < 25; ++i)
      message[p.message_words + i] = s.words[i];
    message[p.message_words + 25] = s.absorbed;
    message[p.message_words + 26] = s.squeezed;
  }
}

struct Shell {
  uint degree, terms, bits, count;
};
inline uint bits_at(device const uint *message, uint start) {
  uint shift = start % 32;
  uint lo = message[start / 32];
  return shift ? (lo >> shift) | (message[start / 32 + 1] << (32 - shift)) : lo;
}
inline bool exceeds(uint4 a, uint4 b) {
  for (int i = 3; i >= 0; --i)
    if (a[i] != b[i])
      return a[i] > b[i];
  return false;
}
inline uint4 subtract_rank(uint4 a, uint4 b) {
  ulong borrow = 0;
  for (uint i = 0; i < 4; ++i) {
    ulong step = ulong(a[i]) - b[i] - borrow;
    a[i] = uint(step);
    borrow = step >> 63;
  }
  return a;
}
kernel void unrank_sparse(device const uint *message [[buffer(0)]],
                          device const uint4 *choose [[buffer(1)]], device int *coins [[buffer(2)]],
                          device const uint *control [[buffer(3)]], constant Shell &p [[buffer(4)]],
                          uint block [[thread_position_in_grid]]) {
  if (block >= p.count)
    return;
  if (control[0]) {
    // Write bounded indexes even on a failure. The host rejects this attempt.
    for (uint i = 0; i < p.terms; ++i)
      coins[block * p.terms + i] = int(i + 1);
    return;
  }
  uint start = block * p.bits;
  uint signs = bits_at(message, start);
  uint rank_bits = p.bits - p.terms;
  uint4 rank = uint4(0);
  for (uint i = 0; 32 * i < rank_bits; ++i) {
    uint n = min(32u, rank_bits - 32 * i);
    uint x = bits_at(message, start + p.terms + 32 * i);
    rank[i] = n == 32 ? x : x & ((1u << n) - 1);
  }
  uint limit = p.degree;
  for (uint k = p.terms; k > 0; --k) {
    device const uint4 *coefficients = choose + k * (p.degree + 1);
    uint lo = k - 1, hi = limit;
    while (hi - lo > 1) {
      uint mid = (lo + hi) / 2;
      if (exceeds(coefficients[mid], rank))
        hi = mid;
      else
        lo = mid;
    }
    rank = subtract_rank(rank, coefficients[lo]);
    coins[block * p.terms + k - 1] = ((signs >> (k - 1)) & 1u) ? -int(lo + 1) : int(lo + 1);
    limit = lo;
  }
}


// The two reductions are low + high and low - high, respectively.
inline F high_half(F cyclic, F negative) {
  return mul(sub(cyclic, negative), F(0x80002c05, 0xffffffff, 0xffffffff, 0x7fffffff));
}

kernel void relation_quotient(device F *cyclic [[buffer(0)]],
                              device const F *negative [[buffer(1)]],
                              constant uint &count [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < count)
    cyclic[i] = high_half(cyclic[i], negative[i]);
}


struct InnerQuotient {
  uint degree, ranks, blocks, terms, embedding;
};
kernel void inner_quotient(device F *cyclic [[buffer(0)]],
                           device const F *negative [[buffer(1)]],
                           device const F *inner [[buffer(2)]],
                           device const int *coins [[buffer(3)]],
                           constant InnerQuotient &p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p.ranks * p.degree)
    return;
  uint rank = i / p.degree, index = i % p.degree;
  F high = F(0);
  // Take the high coefficients of sum(c_b * T_b) before subtracting
  // the high coefficients of the product of A with the recomposed Z.
  for (uint b = 0; b < p.blocks; ++b)
    for (uint t = 0; t < p.terms; ++t) {
      int coin = coins[b * p.terms + t];
      if (!coin)
        continue;
      uint code = uint(abs(coin)) - 1;
      uint shift = p.embedding ? (code % 64) * p.embedding : code;
      if (shift > index) {
        F v = inner[(b * p.ranks + rank) * p.degree + p.degree + index - shift];
        if (p.embedding && code >= 64)
          v = add(v, v);
        high = coin > 0 ? add(high, v) : sub(high, v);
      }
    }
  cyclic[i] = sub(high, high_half(cyclic[i], negative[i]));
}


kernel void clear_witness(device uint *output [[buffer(0)]], constant uint &words [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
  if (i < words)
    output[i] = 0;
}

struct WitnessCopy { uint input, output, words; };
kernel void copy_witness(device const uint *source [[buffer(0)]], device uint *dest [[buffer(1)]],
                          constant WitnessCopy &p [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
  if (i < p.words)
    dest[p.output + i] = source[p.input + i];
}

struct RootDigits { uint output, words, block_words, first, owned, slice_blocks, polynomials; };
kernel void gather_root_digits(device const uint *source [[buffer(0)]],
                               device uint *dest [[buffer(1)]], constant RootDigits &p [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
  if (i >= p.words)
    return;
  uint local = i / p.block_words;
  uint block = p.first + local % p.owned, poly = local / p.owned;
  uint global = (block / p.slice_blocks * p.polynomials + poly) * p.slice_blocks
                + block % p.slice_blocks;
  dest[p.output + i] = source[global * p.block_words + i % p.block_words];
}

struct QuotientDigits { uint output, coefficients, degree, depth, basis; };
kernel void write_quotient_digits(device const F *source [[buffer(0)]],
                                  device uint *dest [[buffer(1)]],
                                  constant QuotientDigits &p [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
  if (4 * i >= p.coefficients)
    return;
  uint stride = p.degree / 4;
  uint offset = p.output + (i / stride) * p.depth * stride + i % stride;
  write_balanced(source + 4 * i, dest + offset, stride, p.depth, p.basis);
}


struct SwitchDraw { uint message_words, alpha_bits, tau0, tau0_bits, tau1, tau1_bits, payload_words; };
kernel void ring_switch_draw(device const ulong *payload [[buffer(0)]],
                              device ulong *message [[buffer(1)]],
                              device F *challenges [[buffer(2)]], device uint *control [[buffer(3)]],
                              constant SwitchDraw &p [[buffer(4)]],
                              uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  device ulong *continuation = message + p.message_words;
  Duplex s;
  for (uint i = 0; i < 25; ++i)
    s.words[i] = continuation[i];
  s.absorbed = uint(continuation[25]);
  s.squeezed = uint(continuation[26]);
  for (uint i = 0; i < (p.payload_words ? p.payload_words : 32); ++i)
    s.put(payload[i]);

  threadgroup uint best[4];
  uint counts[3] = {1u, p.tau0, p.tau1};
  uint bits[3] = {p.alpha_bits, p.tau0_bits, p.tau1_bits};
  uint offset = 0;
  for (uint site = 0; site < 3; ++site) {
    uint nonce = find_work(s, bits[site], lane, best);
    if (nonce == ~0u) {
      if (!lane)
        control[0] = 3;
      return;
    }
    if (lane) {
      s.put(nonce);
      (void)s.take();
    } else {
      control[3 + site] = nonce;
    }
    uint accepted = 0;
    for (uint i = 0; i <= counts[site]; ++i) {
      ulong lo = s.take(), hi = s.take();
      if ((hi != ~0ul || lo < 0xffffffff00005809ul) && accepted < counts[site]) {
        if (!lane)
          challenges[offset + accepted] = pair_words(lo, hi);
        ++accepted;
      }
    }
    if (accepted != counts[site]) {
      if (!lane)
        control[0] = 3;
      return;
    }
    offset += counts[site];
  }
  if (!lane) {
    for (uint i = 0; i < 25; ++i)
      continuation[i] = s.words[i];
    continuation[25] = s.absorbed;
    continuation[26] = s.squeezed;
  }
}

inline F range_tau(device const F *challenges, uint n, uint ring, uint bit) {
  return challenges[1 + (bit + n - ring) % n];
}

struct RangeEquality { uint rounds, count, ring, product; };
inline F read_range_challenge(device const uint *rows, uint round);
kernel void range_equalities(device const uint *challenges [[buffer(0)]],
                             device F *weights [[buffer(1)]],
                             constant RangeEquality &p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.count)
    return;
  uint start = 0;
  for (uint bits = 0; bits < p.rounds; ++bits) {
    uint size = table_size(bits);
    if (i < start + size) {
      uint low = bits / 2, a = 1u << low;
      uint index = i - start;
      uint first = p.rounds - bits;
      uint width = low;
      if (index >= a) {
        index -= a;
        first += low;
        width = bits - low;
      }
      F w = ONE;
      for (uint j = 0; j < width; ++j) {
        F r = p.product ? read_range_challenge(challenges, first + j)
                        : range_tau((device const F *)challenges, p.rounds, p.ring, first + j);
        w = mul(w, (index >> j) & 1u ? r : sub(ONE, r));
      }
      weights[i] = w;
      return;
    }
    start += size;
  }
}

struct RangeRound { uint round, rounds, live, count, groups, message_words, degree, wide; };

inline int range_image_i(device const uint *digits, uint i, uint live) {
  int d = i < live ? int(char(read_byte(digits, i))) : 0;
  return d * (d + 1);
}
inline F range_image(device const uint *digits, uint i, uint live) {
  return integer(range_image_i(digits, i, live));
}
inline F read_range_challenge(device const uint *rows, uint round) {
  uint i = 21 * round + 17;
  return F(rows[i], rows[i + 1], rows[i + 2], rows[i + 3]);
}
kernel void range_coefficients(device const uint *digits [[buffer(0)]],
                                device const F *older [[buffer(1)]],
                                device F *next [[buffer(2)]],
                                device F *partial [[buffer(3)]],
                                constant RangeRound &p [[buffer(4)]],
                                device const F *weights [[buffer(5)]],
                                device const uint *proof [[buffer(6)]],
                                device const F *leaf [[buffer(7)]],
                                uint i [[thread_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]]) {
  F q[4] = {};
  if (i < p.count) {
    uint bits = p.rounds - p.round - 1, offset = 0;
    for (uint j = 0; j < bits; ++j)
      offset += table_size(j);
    uint low = 1u << (bits / 2);
    F eq = mul(weights[offset + (i & (low - 1))], weights[offset + low + i / low]);
    if (!p.round && !p.wide) {
      int a = range_image_i(digits, 2 * i, p.live);
      int b = range_image_i(digits, 2 * i + 1, p.live) - a;
      int a2 = a * a, b2 = b * b;
      q[0] = integer(b * (4 * a2 * a - 60 * a2 + 216 * a - 144));
      q[1] = integer(b2 * (6 * a2 - 60 * a + 108));
      q[2] = integer(b2 * b * (4 * a - 20));
      q[3] = integer(b2 * b2);
    } else {
      F r = read_range_challenge(proof, p.round - 1);
      uint k = 4 * i;
      F a, hi;
      if (!p.round) {
        a = range_image(digits, 2 * i, p.live);
        hi = range_image(digits, 2 * i + 1, p.live);
      } else if (p.round == 1) {
        a = lerp(range_image(digits, k, p.live), range_image(digits, k + 1, p.live), r);
        hi = lerp(range_image(digits, k + 2, p.live), range_image(digits, k + 3, p.live), r);
      } else {
        a = lerp(older[k], older[k + 1], r);
        hi = lerp(older[k + 2], older[k + 3], r);
      }
      if (p.round) {
        next[2 * i] = a;
        next[2 * i + 1] = hi;
      }
      F b = sub(hi, a);
      F s = mul(a, a), t = mul(b, b);
      F a4 = add(add(a, a), add(a, a));
      F a6_minus60 = sub(add(add(a4, a), a), integer(60));
      q[0] = mul(b, sub(add(mul(s, sub(a4, integer(60))), mul(a, integer(216))), integer(144)));
      q[1] = mul(t, add(mul(a, a6_minus60), integer(108)));
      q[2] = mul(mul(t, b), sub(a4, integer(20)));
      q[3] = mul(t, t);
      if (p.wide) {
        F a2 = mul(a, a);
        q[0] = mul(b, add(add(mul(leaf[4], mul(a4, a2)), mul(leaf[3], mul(integer(3), a2))),
                          add(mul(leaf[2], add(a, a)), leaf[1])));
        q[1] = mul(t, add(add(mul(leaf[4], mul(integer(6), a2)), mul(leaf[3], mul(integer(3), a))), leaf[2]));
        q[2] = mul(mul(t, b), add(mul(leaf[4], a4), leaf[3]));
        q[3] = mul(leaf[4], q[3]);
      }
    }
    for (uint j = 0; j < 4; ++j)
      q[j] = mul(eq, q[j]);
  }
  threadgroup F cache[4];
  for (uint j = 0; j < 4; ++j) {
    F value = reduce(q[j], cache, lane);
    if (!lane)
      partial[4 * group + j] = value;
  }
}

inline Duplex range_duplex(device ulong *state) {
  Duplex s;
  for (uint i = 0; i < 25; ++i)
    s.words[i] = state[i];
  s.absorbed = uint(state[25]);
  s.squeezed = uint(state[26]);
  return s;
}
inline void save_range_duplex(thread const Duplex &s, device ulong *state) {
  for (uint i = 0; i < 25; ++i)
    state[i] = s.words[i];
  state[25] = s.absorbed;
  state[26] = s.squeezed;
}
inline void put_field(thread Duplex &s, F x) {
  s.put((ulong(x.y) << 32) | x.x);
  s.put((ulong(x.w) << 32) | x.z);
}
inline bool draw_field(thread Duplex &s, thread F &result) {
  ulong lo = s.take(), hi = s.take();
  ulong spare_lo = s.take(), spare_hi = s.take();
  if (hi != ~0ul || lo < 0xffffffff00005809ul) {
    result = pair_words(lo, hi);
    return true;
  }
  result = pair_words(spare_lo, spare_hi);
  return spare_hi != ~0ul || spare_lo < 0xffffffff00005809ul;
}
kernel void range_advance(device const F *partial [[buffer(0)]],
                           device uint *proof [[buffer(1)]],
                           device ulong *transcript [[buffer(2)]],
                           device uint *control [[buffer(3)]],
                           constant RangeRound &p [[buffer(4)]],
                           uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  threadgroup F cache[4], coeffs[4];
  for (uint j = 0; j < 4; ++j) {
    F local = F(0);
    for (uint k = lane; k < p.groups; k += 128)
      local = add(local, partial[4 * k + j]);
    F q = reduce(local, cache, lane);
    if (!lane)
      coeffs[j] = q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device ulong *state = transcript + p.message_words;
  Duplex s = range_duplex(state);
  for (uint j = 0; j < p.degree; ++j)
    put_field(s, coeffs[j]);
  threadgroup uint best[4];
  uint nonce = find_work(s, p.degree == 2 ? 2 : 3, lane, best);
  if (!lane) {
    F r;
    if (nonce == ~0u || !draw_field(s, r)) {
      control[0] = 4;
      return;
    }
    uint i = 21 * p.round;
    for (uint j = 0; j < 16; ++j)
      proof[i + j] = coeffs[j / 4][j % 4];
    proof[i + 16] = nonce;
    for (uint j = 0; j < 4; ++j)
      proof[i + 17 + j] = r[j];
    save_range_duplex(s, state);
  }
}

struct RangeFinish { uint rounds, message_words, compressed, norm; };
kernel void range_finish(device const F *table [[buffer(0)]],
                          device const uint *proof [[buffer(1)]],
                          device ulong *transcript [[buffer(2)]],
                          device uint *control [[buffer(3)]],
                          constant RangeFinish &p [[buffer(4)]],
                          device uint *output [[buffer(5)]],
                          device const F *z [[buffer(6)]],
                          device F *virtuals [[buffer(7)]],
                          uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  F r_last = read_range_challenge(proof, p.rounds - 1);
  F image = lerp(table[0], table[p.norm ? (1u << (p.rounds - 2)) : 1u], r_last);
  device ulong *state = transcript + p.message_words;
  Duplex s = range_duplex(state);
  if (p.norm) {
    F value = lerp(z[0], F(0), r_last);
    put_field(s, value);
    if (!lane)
      virtuals[0] = value;
  }
  put_field(s, image);
  threadgroup uint best[4];
  for (int i = p.norm ? -1 : p.compressed ? 0 : 1; i < 2; ++i) {
    if (i == 0 && !p.compressed)
      continue;
    uint nonce = find_work(s, 1, lane, best);
    if (nonce == ~0u) {
      if (!lane)
        control[0] = 4;
      return;
    }
    if (lane) {
      s.put(nonce);
      (void)s.take();
    }
    F r;
    if (!draw_field(s, r)) {
      if (!lane)
        control[0] = 4;
      return;
    }
    if (!lane) {
      output[i < 0 ? 20 : 4 + i] = nonce;
      for (uint j = 0; j < 4; ++j)
        output[(i < 0 ? 16 : 8 + 4 * i) + j] = r[j];
    }
  }
  if (!lane) {
    for (uint j = 0; j < 4; ++j)
      output[j] = image[j];
    save_range_duplex(s, state);
  }
}

struct Stage2Geometry {
  uint degree, positions, ranks, blocks, polys, slices, fold_depth, lanes;
  uint b_degree, d_degree, d_rows, depth, basis, terms, retained, alignment;
  uint ends[9];
};

inline F field_pow(F base, uint exponent) {
  F v = ONE;
  while (exponent) {
    if (exponent & 1u)
      v = mul(v, base);
    exponent >>= 1u;
    if (exponent)
      base = mul(base, base);
  }
  return v;
}

kernel void evaluate_keys(device const F *setup [[buffer(0)]],
                          device const F *challenges [[buffer(1)]],
                          device F *values [[buffer(2)]],
                          constant Stage2Geometry &p [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
  uint d = p.degree;
  uint t = p.depth * p.blocks * p.polys * p.ranks * d / (p.b_degree * p.slices);
  uint e = p.depth * p.blocks * p.polys * p.retained / p.d_degree;
  uint f = 4 * p.b_degree * p.slices, h = 4 * p.d_degree * p.d_rows;
  uint counts[6] = {p.ranks * p.positions, t, f, 256, e * p.d_rows, h};
  uint degrees[6] = {d, p.b_degree, 32, 16, p.d_degree, 32};
  uint ring = i;
  for (uint role = 0; role < 6; ++role) {
    uint n = degrees[role];
    if (ring < counts[role]) {
      F alpha = challenges[0], v = F(0);
      for (uint k = n; k > 0; --k)
        v = add(mul(v, alpha), setup[ring * n + k - 1]);
      values[i] = v;
      return;
    }
    ring -= counts[role];
  }
}

struct Stage2Factor { F ordinary, opening, quadratic, packing; };
struct Stage2Basis {
  F alpha[513], gadget[43], binary[128], beta[32];
  F opening_lanes[32], positions[1024], blocks[128];
  Stage2Factor low[16];
};

inline F equality_stage1_bit(device const uint *rounds, uint index, uint start, uint count) {
  F result = ONE;
  for (uint k = 0; k < count; ++k) {
    F r = read_range_challenge(rounds, start + k);
    result = mul(result, (index >> k) & 1u ? r : sub(ONE, r));
  }
  return result;
}

kernel void stage2_basis(device const F *challenges [[buffer(0)]],
                         device const F *query [[buffer(1)]],
                         device const uint *range [[buffer(2)]],
                         device Stage2Basis &table [[buffer(3)]],
                         constant Stage2Geometry &p [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
  uint d = p.degree;
  if (i < 513)
    table.alpha[i] = field_pow(challenges[0], i);
  if (i < 43)
    table.gadget[i] = field_pow(integer(1 << p.basis), i);
  if (i < 128)
    table.binary[i] = field_pow(integer(2), i);
  uint n = ctz(p.lanes) + 4;
  uint rows = p.ranks + p.slices + p.d_rows + 6 - 4 * uint(p.ends[0] == 1);
  uint row_domain = 1u << (32u - clz(rows - 1));
  if (i < row_domain)
    table.beta[i] = eq_axis(challenges + 1 + n, i, row_domain);
  uint embedding = d / p.retained;
  if (i < p.retained / 16)
    table.opening_lanes[i] = eq_axis(query + ctz(embedding) + 4, i, p.retained / 16);
  if (i < p.positions)
    table.positions[i] = eq_axis(query + ctz(d), i, p.positions);
  if (i < p.blocks)
    table.blocks[i] = eq_axis(query + ctz(d) + ctz(p.positions), i, 1u << (32u - clz(p.blocks - 1)));
  if (i < 16) {
    table.low[i].ordinary = field_pow(challenges[0], i);
    table.low[i].opening = eq_axis(query + ctz(embedding), i, 16);
    table.low[i].packing = mul(field_pow(challenges[0], i / embedding),
                               eq_axis(query, i % embedding, embedding));
    table.low[i].quadratic = equality_stage1_bit(range, i, 0, 4);
  }
}

inline uint align_up32(uint x, uint n) { return (x + n - 1) & ~(n - 1); }

kernel void stage2_lanes(device const F *keys [[buffer(0)]],
                         device const Stage2Basis &table [[buffer(1)]],
                         device const F *gamma [[buffer(2)]],
                         device const int *coins [[buffer(3)]],
                         constant Stage2Geometry &p [[buffer(4)]],
                         device const uint *range [[buffer(5)]],
                         device const uint *terminal [[buffer(6)]],
                         device Stage2Factor *out [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= p.lanes)
    return;
  uint d = p.degree, d_lanes = d / 16, retained = p.retained;
  uint embed = d / retained, e_block = retained * p.depth / 16;
  uint t_block = d_lanes * p.depth * p.ranks, z_size = d_lanes * p.positions * p.fold_depth;
  uint b_count = 16 * t_block * p.blocks * p.polys / (p.b_degree * p.slices);
  uint e_count = 16 * e_block * p.blocks * p.polys / p.d_degree;
  uint a_key = 0, b_key = p.ranks * p.positions, f_key = b_key + b_count;
  uint g_key = f_key + 4 * p.b_degree * p.slices, d_key = g_key + 256, h_key = d_key + e_count * p.d_rows;
  uint b_row = 1 + p.ranks, d_row = b_row + p.slices;
  uint f_row = d_row + p.d_rows, h_row = f_row + 1, g_row = h_row + 1, j_row = g_row + 1;
  device const F *beta = table.beta;
  device const F *gadget = table.gadget;
  F ordinary = F(0), opening = F(0), packing = F(0);
  bool bin = false, occupied = false;
  uint start = 0;
  for (uint chunk = 0; chunk < 8; ++chunk) {
    uint first = p.ends[chunk], owned = p.ends[chunk + 1] - first;
    uint e_size = owned * p.polys * e_block, t_size = owned * p.polys * t_block;
    uint e_start = start + z_size, t_start = e_start + e_size, end = t_start + t_size;
    if (i < end) {
      if (i < e_start) {
        uint k = i - start, position = k / (p.fold_depth * d_lanes);
        F value = F(0);
        for (uint row = 0; row < p.ranks; ++row)
          value = add(value, mul(beta[1 + row], keys[a_key + row * p.positions + position]));
        F g = gadget[(k / d_lanes) % p.fold_depth];
        uint coefficient = 16 * (k % d_lanes);
        ordinary = sub(F(0), mul(mul(value, g), table.alpha[coefficient]));
        packing = sub(F(0), mul(mul(mul(beta[0], table.positions[position]), g),
                                table.alpha[coefficient / embed]));
      } else {
        bool t = i >= t_start;
        uint k = i - (t ? t_start : e_start), width = t ? t_block : e_block;
        uint instance = k / width, poly = instance / owned, block = first + instance % owned;
        uint role_lanes = (t ? p.b_degree : p.d_degree) / 16;
        uint coeff_lanes = (t ? d : retained) / 16;
        uint j = k % width, rank = j / (coeff_lanes * p.depth), within = j % (coeff_lanes * p.depth);
        uint subring = within / (p.depth * role_lanes), digit = within / role_lanes % p.depth;
        uint coeff = within % role_lanes;
        uint slice_blocks = p.blocks / p.slices;
        uint per_slice = t ? slice_blocks : p.blocks;
        uint source_ring = (poly * per_slice + block % per_slice) * width / role_lanes + j / role_lanes;
        uint first_coin = (poly * p.blocks + block) * p.terms;
        F c = F(0);
        for (uint a = 0; a < p.terms; ++a) {
          int coin = coins[first_coin + a];
          uint code = uint(abs(coin)) - 1, shift = code % retained;
          F v = table.alpha[shift * (t ? embed : 1)];
          if (code >= retained)
            v = add(v, v);
          c = coin > 0 ? add(c, v) : sub(c, v);
        }
        uint local = subring * role_lanes + coeff;
        F factor = mul(gadget[digit], table.alpha[16 * local]);
        ordinary = mul(mul(c, beta[t ? 1 + rank : 0]), factor);
        F matrix = F(0);
        if (t) {
          matrix = mul(beta[b_row + block / slice_blocks], keys[b_key + source_ring]);
        } else {
          for (uint row = 0; row < p.d_rows; ++row)
            matrix = add(matrix, mul(beta[d_row + row], keys[d_key + row * e_count + source_ring]));
          F value = mul(beta[j_row + 1], p.polys == 1 ? ONE : gamma[poly]);
          value = mul(value, table.blocks[block]);
          opening = mul(mul(value, gadget[digit]), table.opening_lanes[local]);
        }
        ordinary = add(ordinary, mul(matrix, table.alpha[16 * coeff]));
      }
      occupied = true;
      break;
    }
    start = align_up32(end, p.alignment);
    if (i < start) {
      occupied = true;
      break;
    }
  }
  if (!occupied) {
    uint row_count = j_row + 1;
    for (uint row = 0; row < row_count; ++row) {
      uint ring = row == 0 ? retained : row < b_row ? d : row < d_row ? p.b_degree
                 : row < f_row ? p.d_degree : row <= h_row ? 32 : 16;
      if (row == f_row || row == g_row) {
        start = align_up32(start, row == f_row ? min(retained, min(p.b_degree, p.d_degree)) / 16 : 1u);
        for (uint side = 0; side < 2; ++side) {
          uint image = row == f_row ? (side ? p.d_degree * p.d_rows : p.b_degree * p.slices) : 32u;
          uint words = image * 8;
          if (i >= start && i < start + words) {
            uint k = i - start, bit = k / (image / 16), piece = k % (image / 16);
            uint key = row == f_row ? (side ? h_key : f_key) : g_key;
            uint prior_ring = row == f_row ? (side ? p.d_degree : p.b_degree) : 32;
            uint prior_row = row == f_row ? ((side ? d_row : b_row) + piece / (prior_ring / 16)) : f_row + side;
            F a = mul(mul(beta[row + side], keys[key + k / (ring / 16)]), table.alpha[16 * (k % (ring / 16))]);
            F b = mul(mul(beta[prior_row], table.binary[bit]), table.alpha[16 * (piece % (prior_ring / 16))]);
            ordinary = sub(a, b);
            bin = true;
          }
          start += words;
        }
      }
      uint width = ring / 16, end = start + p.depth * width;
      if (i >= start && i < end) {
        uint k = i - start;
        F a = mul(mul(beta[row], gadget[k / width]), table.alpha[16 * (k % width)]);
        ordinary = sub(F(0), mul(a, add(ONE, table.alpha[ring])));
      }
      start = end;
    }
  }
  F rho = F(terminal[8], terminal[9], terminal[10], terminal[11]);
  F mixing = F(terminal[12], terminal[13], terminal[14], terminal[15]);
  F eq = equality_stage1_bit(range, i, 4, ctz(p.lanes));
  out[i] = {ordinary, opening, mul(eq, bin ? add(mixing, rho) : mixing), packing};
}

struct Stage2Round { uint round, count, live, low, groups, message_words, reduced; };

inline Stage2Factor combine_factors(device const Stage2Factor *lo, device const Stage2Factor *hi,
                                    uint i, uint low) {
  Stage2Factor a = lo[i % low], b = hi[i / low];
  return {mul(a.ordinary, b.ordinary), mul(a.opening, b.opening),
          mul(a.quadratic, b.quadratic), mul(a.packing, b.packing)};
}

kernel void stage2_coefficients(device const uint *digits [[buffer(0)]],
                                 device const F *current [[buffer(1)]],
                                 device const Stage2Factor *lo [[buffer(2)]],
                                 device const Stage2Factor *hi [[buffer(3)]],
                                 constant Stage2Round &p [[buffer(4)]],
                                 device F *partial [[buffer(5)]],
                                 device const F *linear [[buffer(6)]],
                                 uint i [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]],
                                 uint group [[threadgroup_position_in_grid]]) {
  F q[3] = {};
  if (i < p.count) {
    uint j = 2 * i;
    F a = p.round ? current[j] : integer(j < p.live ? int(char(read_byte(digits, j))) : 0);
    F b = p.round ? current[j + 1] : integer(j + 1 < p.live ? int(char(read_byte(digits, j + 1))) : 0);
    b = sub(b, a);
    Stage2Factor x = combine_factors(lo, hi, j, p.low), y = combine_factors(lo, hi, j + 1, p.low);
    F m = add(add(x.ordinary, x.opening), x.packing);
    F hi_m = add(add(y.ordinary, y.opening), y.packing);
    if (p.reduced) {
      m = linear[j << p.round];
      hi_m = linear[(j + 1) << p.round];
    }
    F dm = sub(hi_m, m), e = x.quadratic, f = sub(y.quadratic, e);
    F b2 = mul(b, b);
    q[0] = add(mul(a, m), mul(e, mul(a, add(a, ONE))));
    q[1] = add(add(mul(b, dm), mul(e, b2)), mul(f, mul(b, add(add(a, a), ONE))));
    q[2] = mul(f, b2);
  }
  threadgroup F cache[4];
  for (uint k = 0; k < 3; ++k) {
    F value = reduce(q[k], cache, lane);
    if (!lane)
      partial[3 * group + k] = value;
  }
}

kernel void stage2_advance(device const F *partial [[buffer(0)]],
                            device uint *proof [[buffer(1)]],
                            device ulong *transcript [[buffer(2)]],
                            device uint *control [[buffer(3)]],
                            constant Stage2Round &p [[buffer(4)]],
                            uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  threadgroup F cache[4], coeffs[3];
  for (uint k = 0; k < 3; ++k) {
    F local = F(0);
    for (uint j = lane; j < p.groups; j += 128)
      local = add(local, partial[3 * j + k]);
    F q = reduce(local, cache, lane);
    if (!lane)
      coeffs[k] = q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device ulong *state = transcript + p.message_words;
  Duplex s = range_duplex(state);
  for (uint k = 0; k < 3; ++k)
    put_field(s, coeffs[k]);
  threadgroup uint best[4];
  uint nonce = find_work(s, 2, lane, best);
  if (!lane) {
    F r;
    if (nonce == ~0u || !draw_field(s, r)) {
      control[0] = 5;
      return;
    }
    uint j = 17 * p.round;
    for (uint k = 0; k < 12; ++k)
      proof[j + k] = coeffs[k / 4][k % 4];
    proof[j + 12] = nonce;
    for (uint k = 0; k < 4; ++k)
      proof[j + 13 + k] = r[k];
    save_range_duplex(s, state);
  }
}

inline F stage2_challenge(device const uint *proof, uint round) {
  uint i = 17 * round + 13;
  return F(proof[i], proof[i + 1], proof[i + 2], proof[i + 3]);
}

kernel void stage2_bind(device const uint *digits [[buffer(0)]],
                         device const F *current [[buffer(1)]],
                         device F *next [[buffer(2)]],
                         device const uint *proof [[buffer(3)]],
                         constant Stage2Round &p [[buffer(4)]],
                         device const Stage2Factor *factors [[buffer(5)]],
                         device Stage2Factor *bound [[buffer(6)]],
                         device F *linear [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
  F r = stage2_challenge(proof, p.round);
  if (i < p.count) {
    uint j = 2 * i;
    F a = p.round ? current[j] : integer(j < p.live ? int(char(read_byte(digits, j))) : 0);
    F b = p.round ? current[j + 1] : integer(j + 1 < p.live ? int(char(read_byte(digits, j + 1))) : 0);
    next[i] = lerp(a, b, r);
    if (p.reduced)
      linear[j << p.round] = lerp(linear[j << p.round], linear[(j + 1) << p.round], r);
  }
  uint factor_count = p.low > 1 ? p.low / 2 : p.count;
  if (i < factor_count) {
    Stage2Factor a = factors[2 * i], b = factors[2 * i + 1];
    bound[i] = {lerp(a.ordinary, b.ordinary, r), lerp(a.opening, b.opening, r),
                lerp(a.quadratic, b.quadratic, r), lerp(a.packing, b.packing, r)};
  }
}

kernel void stage2_finish(device const F *evaluation [[buffer(0)]],
                           device ulong *transcript [[buffer(1)]],
                           device F *output [[buffer(2)]],
                           constant uint &message_words [[buffer(4)]]) {
  F x = evaluation[0];
  device ulong *state = transcript + message_words;
  Duplex s = range_duplex(state);
  put_field(s, x);
  save_range_duplex(s, state);
  output[0] = x;
}

struct RecursiveGeometry { uint degree, positions, blocks, live, basis, depth, raw; };
kernel void recursive_equalities(device const uint *stage2 [[buffer(0)]],
                                  device F *point [[buffer(1)]],
                                  device F *weights [[buffer(2)]],
                                  constant RecursiveGeometry &p [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
  uint degree = p.degree;
  uint block_domain = 1u << (32u - clz(p.blocks - 1));
  uint coeff_bits = ctz(degree), pos_bits = ctz(p.positions);
  if (i < coeff_bits + pos_bits + ctz(block_domain))
    point[i] = stage2_challenge(stage2, i);
  uint suffix = degree + p.positions + block_domain;
  uint split = degree / 64;
  if (i < 2) {
    F r = stage2_challenge(stage2, 0);
    weights[suffix + i] = split == 1 ? ONE : i ? r : sub(ONE, r);
  }
  if (i < 64) {
    F w = ONE;
    for (uint bit = 0; bit < 6; ++bit) {
      F r = stage2_challenge(stage2, bit + ctz(split));
      w = mul(w, (i >> bit) & 1u ? r : sub(ONE, r));
    }
    weights[suffix + 2 + i] = w;
  }
  uint start = 0, count = degree;
  for (uint axis = 0; axis < 3; ++axis) {
    if (i < start + count) {
      uint idx = i - start, bit_start = axis == 0 ? 0 : axis == 1 ? coeff_bits : coeff_bits + pos_bits;
      F w = ONE;
      for (uint bit = 0; bit < ctz(count); ++bit) {
        F r = stage2_challenge(stage2, bit_start + bit);
        w = mul(w, (idx >> bit) & 1u ? r : sub(ONE, r));
      }
      weights[i] = w;
      return;
    }
    start += count;
    count = axis == 0 ? p.positions : block_domain;
  }
}

kernel void recursive_partials(device const uint *witness [[buffer(0)]],
                                device const F *weights [[buffer(1)]],
                                device F *partials [[buffer(2)]],
                                constant RecursiveGeometry &p [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
  if (i >= 64 * p.blocks)
    return;
  uint kept = i % 64, block = i / 64, split = p.degree / 64;
  F e = F(0);
  for (uint u = 0; u < split; ++u) {
    F value = F(0);
    for (uint position = 0; position < p.positions; ++position) {
      uint address = (block * p.positions + position) * p.degree + kept * split + u;
      if (address < p.live) {
        int d = int(char(read_byte(witness, address)));
        if (d)
          value = add(value, mul(weights[p.degree + position], integer(d)));
      }
    }
    // The low bit is the packing axis if the A ring has degree 128.
    F weight = weights[p.degree + p.positions + (1u << (32u - clz(p.blocks - 1))) + u];
    e = add(e, mul(weight, value));
  }
  partials[i] = e;
}

kernel void recursive_value(device const F *partials [[buffer(0)]],
                             device const F *weights [[buffer(1)]],
                             device F *value [[buffer(2)]],
                             device const F *incoming [[buffer(3)]],
                             constant RecursiveGeometry &p [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]]) {
  uint bd = 1u << (32u - clz(p.blocks - 1));
  uint offset = p.degree + p.positions + bd + 2;
  F v = F(0);
  for (uint i = lane; i < 64 * p.blocks; i += 128) {
    F coeff = weights[offset + (i % 64)];
    F block = weights[p.degree + p.positions + i / 64];
    v = add(v, mul(partials[i], mul(coeff, block)));
  }
  threadgroup F cache[4];
  v = reduce(v, cache, lane);
  if (!lane) {
    value[0] = v;
    value[1] = *incoming;
  }
}

struct ContinueDraw { uint input_words, output_words, rounds, nonce, work, payload_fields; };
kernel void recursive_draw(device const ulong *previous [[buffer(0)]],
                            device const F *point [[buffer(1)]],
                            device const F *claims [[buffer(2)]],
                            device const F *payload [[buffer(3)]],
                            constant ContinueDraw &p [[buffer(4)]],
                            device ulong *message [[buffer(5)]],
                            device uint *control [[buffer(6)]],
                            uint lane [[thread_index_in_threadgroup]]) {
  if (any(claims[0] != claims[1])) {
    if (!lane)
      control[0] = 2;
    return;
  }
  Duplex s;
  for (uint i = 0; i < 25; ++i)
    s.words[i] = previous[p.input_words + i];
  s.absorbed = uint(previous[p.input_words + 25]);
  s.squeezed = uint(previous[p.input_words + 26]);
  for (uint i = 0; i < p.rounds; ++i)
    put_field(s, point[i]);
  put_field(s, claims[0]);
  for (uint i = 0; i < (p.payload_fields ? p.payload_fields : 16); ++i)
    put_field(s, payload[i]);
  s.put(p.nonce);
  threadgroup uint best[4];
  uint work = find_work(s, p.work, lane, best);
  if (!lane) {
    control[0] = uint(work == ~0u);
    control[1] = work;
    for (uint i = 0; i < p.output_words; ++i)
      message[i] = s.take();
    save_range_duplex(s, message + p.output_words);
  }
}

inline void unrank_64(ulong rank, uint k, uint limit, device const uint4 *choose,
                      thread uint *positions) {
  while (k) {
    device const uint4 *row = choose + 65 * k;
    uint lo = k - 1, hi = limit;
    while (hi - lo > 1) {
      uint mid = (lo + hi) / 2;
      ulong v = (ulong(row[mid].y) << 32) | row[mid].x;
      if (v > rank)
        hi = mid;
      else
        lo = mid;
    }
    rank -= (ulong(row[lo].y) << 32) | row[lo].x;
    positions[--k] = lo;
    limit = lo;
  }
}

template <uint Twos, uint RankBits>
inline bool decode_recursive_coin(device const uint *message, device const uint4 *choose,
                                  uint candidate, thread int *out) {
  constexpr uint terms = 31 + Twos;
  uint start = (terms + RankBits) * candidate;
  ulong signs = ulong(bits_at(message, start)) |
                (ulong(bits_at(message, start + 32) & ((1u << (terms - 32)) - 1)) << 32);
  uint rank[3] = {bits_at(message, start + terms), bits_at(message, start + terms + 32),
                  bits_at(message, start + terms + 64) & ((1u << (RankBits - 64)) - 1)};
  constexpr ulong denominator = 1777090076065542336ul;
  ulong low = 0, high = 0;
  for (int i = RankBits - 1; i >= 0; --i) {
    low = (low << 1) | ((rank[i / 32] >> (i % 32)) & 1u);
    high <<= 1;
    if (low >= denominator) {
      low -= denominator;
      high |= 1;
    }
  }
  if (Twos == 11 && high >= 193536720ul)
    return false;
  uint one[31], two[Twos];
  unrank_64(low, 31, 64, choose, one);
  unrank_64(high, Twos, 33, choose, two);
  uint taken = 0;
  for (uint j = 0; j < terms; ++j) {
    uint code;
    if (j < 31) {
      code = one[j] + 1;
    } else {
      uint pos = two[j - 31] + taken;
      while (taken < 31 && one[taken] <= pos) {
        ++taken;
        ++pos;
      }
      code = 65 + pos;
    }
    out[j] = (signs >> j) & 1ul ? -int(code) : int(code);
  }
  return true;
}

kernel void recursive_coins(device const uint *message [[buffer(0)]],
                             device const uint4 *choose [[buffer(1)]],
                             device int *coins [[buffer(2)]],
                             device const uint *control [[buffer(3)]],
                             constant uint &blocks [[buffer(4)]],
                             uint block [[thread_position_in_grid]]) {
  if (block >= blocks)
    return;
  int decoded[41];
  bool valid = !control[0] && decode_recursive_coin<10, 87>(message, choose, block, decoded);
  for (uint j = 0; j < 41; ++j)
    coins[block * 41 + j] = valid ? decoded[j] : 0;
}

kernel void recursive_spectra(device const int *coins [[buffer(0)]],
                               device const uint *t [[buffer(1)]],
                               device uint *out [[buffer(2)]],
                               constant uint2 &dims [[buffer(4)]],
                               uint block [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
  uint degree = dims.x, terms = dims.y ? dims.y : 41u;
  uint mod = t[0], stride = degree / 64;
  threadgroup uint data[128];
  for (uint i = lane; i < degree; i += degree / 2)
    data[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = lane; j < terms; j += degree / 2) {
    int coin = coins[block * terms + j];
    if (!coin)
      continue;
    uint code = uint(abs(coin)) - 1, pos = (code % 64) * stride, a = 1 + code / 64;
    data[bit_reverse(pos, degree)] = product_mod(coin > 0 ? a : mod - a, t[8 + pos], mod);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fft(data, t + 8 + degree, degree, mod, lane);
  for (uint i = lane; i < degree; i += degree / 2)
    out[block * degree + i] = data[i];
}

kernel void recursive_response(device const uint *witness [[buffer(0)]],
                                device const uint *spectra [[buffer(1)]],
                                device const uint *t [[buffer(2)]],
                                device uint *output [[buffer(3)]],
                                constant RecursiveGeometry &p [[buffer(4)]],
                                device const uint *bounds [[buffer(5)]],
                                device atomic_uint *overflow [[buffer(6)]],
                                uint lane [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]]) {
  uint degree = p.degree, mod = t[0], end = bounds[group / p.positions + 1];
  uint first = bounds[group / p.positions], column = group % p.positions;
  threadgroup uint data[128];
  uint2 sums = uint2(0);
  for (uint block = first; block < end; ++block) {
    for (uint i = lane; i < degree; i += degree / 2) {
      uint j = bit_reverse(i, degree), address = (block * p.positions + column) * degree + j;
      int d = address < p.live ? int(char(read_byte(witness, address))) : 0;
      data[i] = product_mod(d >= 0 ? uint(d) : mod - uint(-d), t[8 + j], mod);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fft(data, t + 8 + degree, degree, mod, lane);
    for (uint j = 0; j < 2; ++j) {
      uint i = lane + j * degree / 2;
      uint sum = sums[j] + product_mod(data[i], spectra[block * degree + i], mod);
      sums[j] = sum < mod ? sum : sum - mod;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  data[bit_reverse(lane, degree)] = sums.x;
  data[bit_reverse(lane + degree / 2, degree)] = sums.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fft(data, t + 8 + 2 * degree, degree, mod, lane);
  int coefficients[4];
  if (lane < degree / 4) {
    for (uint j = 0; j < 4; ++j) {
      uint k = 4 * lane + j;
      uint v = product_mod(product_mod(data[k], t[1], mod), t[8 + 3 * degree + k], mod);
      coefficients[j] = v > mod / 2 ? int(v) - int(mod) : int(v);
    }
    if (p.raw) {
      for (uint j = 0; j < 4; ++j)
        output[group * degree + 4 * lane + j] = uint(coefficients[j]);
      return;
    }
    uint base = 1u << p.basis;
    for (uint k = 0; k < p.depth; ++k) {
      uint packed = 0;
      for (uint j = 0; j < 4; ++j) {
        uint bits = uint(coefficients[j]) & (base - 1);
        int d = bits < base / 2 ? int(bits) : int(bits) - int(base);
        packed |= (uint(d) & 255u) << (8 * j);
        coefficients[j] = (coefficients[j] - d) / int(base);
      }
      output[(group * p.depth + k) * degree / 4 + lane] = packed;
    }
    if (coefficients[0] || coefficients[1] || coefficients[2] || coefficients[3])
      atomic_store_explicit(overflow, 1u, memory_order_relaxed);
  }
}

kernel void recursive_packing_quotient(device const F *partials [[buffer(0)]],
                                        device const int *coins [[buffer(1)]],
                                        device F *q [[buffer(2)]],
                                        constant uint &blocks [[buffer(4)]],
                                        uint i [[thread_position_in_grid]]) {
  if (i >= 64)
    return;
  F v = F(0);
  for (uint b = 0; b < blocks; ++b)
    for (uint j = 0; j < 41; ++j) {
      int coin = coins[b * 41 + j];
      if (!coin)
        continue;
      uint code = uint(abs(coin)) - 1, shift = code % 64;
      if (shift > i) {
        F x = partials[b * 64 + 64 + i - shift];
        if (code >= 64)
          x = add(x, x);
        v = coin > 0 ? add(v, x) : sub(v, x);
      }
    }
  q[i] = v;
}

inline F product_vertex(device const uint *digits, device const F *lut,
                        uint i, uint live, uint child, uint entries) {
  int d = i < live ? int(char(read_byte(digits, i))) : 0;
  uint k = uint(d < 0 ? -1 - d : d);
  return k < entries ? lut[entries * child + k] : F(0);
}

kernel void range_product(device const uint *digits [[buffer(0)]],
                           device F *folded [[buffer(1)]],
                           device const F *lut [[buffer(2)]],
                           device F *partial [[buffer(3)]],
                           constant RangeRound &p [[buffer(4)]],
                           device const F *eqs [[buffer(5)]],
                           device const uint *proof [[buffer(6)]],
                           device const F *parent_batch [[buffer(7)]],
                           uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]]) {
  F q[4] = {};
  if (i < p.count) {
    uint arity = p.degree, child_count = p.wide & 255u, entries = p.wide >> 8;
    uint plane = 1u << (p.rounds - 2);
    F r0 = p.round > 0 ? read_range_challenge(proof, 0) : F(0);
    F r1 = p.round > 1 ? read_range_challenge(proof, 1) : F(0);
    F r = p.round > 2 ? read_range_challenge(proof, p.round - 1) : F(0);
    for (uint parent = 0; parent < child_count / arity; ++parent) {
      F poly[5] = {ONE, F(0), F(0), F(0), F(0)};
      for (uint j = 0; j < arity; ++j) {
        uint child = parent * arity + j;
        F lo, hi;
        if (p.round < 3) {
          uint width = 1u << p.round, base = 2 * i * width;
          F a[2];
          for (uint side = 0; side < 2; ++side) {
            uint start = base + side * width;
            F x = product_vertex(digits, lut, start, p.live, child, entries);
            if (p.round > 0)
              x = lerp(x, product_vertex(digits, lut, start + 1, p.live, child, entries), r0);
            if (p.round == 2) {
              F y = lerp(product_vertex(digits, lut, start + 2, p.live, child, entries),
                         product_vertex(digits, lut, start + 3, p.live, child, entries), r0);
              x = lerp(x, y, r1);
            }
            a[side] = x;
          }
          lo = a[0];
          hi = a[1];
          if (p.round == 2) {
            folded[child * plane + 2 * i] = lo;
            folded[child * plane + 2 * i + 1] = hi;
          }
        } else {
          uint stride = 1u << (p.round - 3);
          uint start = child * plane + 4 * i * stride;
          lo = lerp(folded[start], folded[start + stride], r);
          hi = lerp(folded[start + 2 * stride], folded[start + 3 * stride], r);
          folded[start] = lo;
          folded[start + 2 * stride] = hi;
        }
        F diff = sub(hi, lo);
        for (uint k = j + 1; k; --k)
          poly[k] = add(mul(poly[k], lo), mul(poly[k - 1], diff));
        poly[0] = mul(poly[0], lo);
      }
      F weight = parent ? parent_batch[9] : ONE;
      for (uint k = 0; k < arity; ++k)
        q[k] = add(q[k], mul(weight, poly[k + 1]));
    }
    uint bits = p.rounds - p.round - 1, offset = 0;
    for (uint j = 0; j < bits; ++j)
      offset += table_size(j);
    uint low = 1u << (bits / 2);
    F eq = mul(eqs[offset + (i & (low - 1))], eqs[offset + low + i / low]);
    for (uint k = 0; k < arity; ++k)
      q[k] = mul(q[k], eq);
  }
  threadgroup F cache[4];
  for (uint k = 0; k < 4; ++k) {
    F v = reduce(q[k], cache, lane);
    if (!lane)
      partial[4 * group + k] = v;
  }
}

struct ProductFinish { uint rounds, message_words, children, work; };
kernel void range_product_finish(device const F *table [[buffer(0)]],
                                  device const uint *proof [[buffer(1)]],
                                  device ulong *transcript [[buffer(2)]],
                                  device uint *control [[buffer(3)]],
                                  constant ProductFinish &p [[buffer(4)]],
                                  device uint *output [[buffer(5)]],
                                  uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  uint plane = 1u << (p.rounds - 2);
  F r = read_range_challenge(proof, p.rounds - 1);
  device ulong *state = transcript + p.message_words;
  Duplex s = range_duplex(state);
  for (uint j = 0; j < p.children; ++j) {
    F v = lerp(table[j * plane], table[j * plane + plane / 2], r);
    put_field(s, v);
    if (!lane)
      for (uint i = 0; i < 4; ++i)
        output[4 * j + i] = v[i];
  }
  threadgroup uint best[4];
  uint nonce = find_work(s, p.work, lane, best);
  if (!lane) {
    F gamma;
    if (nonce == ~0u || !draw_field(s, gamma)) {
      control[0] = 4;
      return;
    }
    output[32] = nonce;
    for (uint i = 0; i < 4; ++i)
      output[36 + i] = gamma[i];
    save_range_duplex(s, state);
  }
}

kernel void batch_range_leaves(device const F *leaf [[buffer(0)]],
                                device const F *batch [[buffer(1)]],
                                device F *out [[buffer(2)]],
                                constant uint &children [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
  if (i >= 5)
    return;
  F gamma = batch[9], power = ONE, v = F(0);
  for (uint k = 0; k < children; ++k) {
    v = add(v, mul(power, leaf[5 * k + i]));
    power = mul(power, gamma);
  }
  out[i] = v;
}

// All levels in the reduced-evaluation suffix use degree-64 A, B and D.
struct Residues {
  uint positions, rank_a, rank_b, blocks, depth, fold_depth, basis;
  uint live, rounds, compressed, terms, norm;
};

inline F reduced_key(device const F *setup, uint position, uint width, uint rows,
                     device const F *beta, uint n, uint j) {
  F value = F(0);
  for (uint row = 0; row < rows; ++row)
    value = add(value, mul(beta[row], setup[(row * width + position) * n + j]));
  return value;
}
kernel void reduced_relation(device const F *setup [[buffer(0)]],
                              device const F *point [[buffer(1)]],
                              device const F *challenge [[buffer(2)]],
                              device const int *coins [[buffer(3)]],
                              constant Residues &p [[buffer(4)]],
                              device F *linear [[buffer(5)]],
                              device const Stage2Basis &table [[buffer(6)]],
                              device const uint *stage1 [[buffer(7)]],
                              device const uint *terminal [[buffer(8)]],
                              uint i [[thread_position_in_grid]]) {
  uint z = p.positions * p.fold_depth * 64, e = p.blocks * p.depth * 64;
  uint t = e * p.rank_a;
  uint index = 64 * i;
  if (index >= (1u << p.rounds))
    return;
  device const F *beta = table.beta;
  uint b = 1 + p.rank_a, d = b + p.rank_b;
  uint open = d + (p.compressed ? 5 : 1);
  if (index >= p.live) {
    for (uint k = 0; k < 64; ++k)
      linear[index + k] = F(0);
    return;
  }
  F alpha = challenge[0];
  if (index < z + e + t) {
    uint relative = index < z ? index : index < z + e ? index - z : index - z - e;
    uint ring = relative / 64, depth = index < z ? p.fold_depth : p.depth;
    uint block = ring / (p.depth * (index < z + e ? 1 : p.rank_a));
    F gadget = table.gadget[ring % depth];
    uint width = index < z ? p.positions : index < z + e ? e / 64 : t / 64;
    uint rows = index < z ? p.rank_a : index < z + e ? 1u : p.rank_b;
    device const F *weights = beta + (index < z ? 1 : index < z + e ? d : b);
    uint slot = index < z ? ring / depth : ring;
    F c[64];
    for (uint j = 0; j < 64; ++j)
      c[j] = F(0);
    if (index >= z) {
      for (uint j = 0; j < p.terms; ++j) {
        int coin = coins[p.terms * block + j];
        uint code = uint(abs(coin)) - 1;
        if (coin)
          c[code % 64] = integer((code >= 64 ? 2 : 1) * (coin < 0 ? -1 : 1));
      }
    }
    F c_scale = mul(beta[index < z + e ? 0 : 1 + (ring / p.depth) % p.rank_a], gadget);
    F kappa = F(0), kappa_c = F(0);
    for (uint j = 64; j > 0; --j) {
      kappa = add(mul(alpha, kappa), reduced_key(setup, slot, width, rows, weights, 64, j - 1));
      kappa_c = add(mul(alpha, kappa_c), c[j - 1]);
    }
    F block_w = index >= z && index < z + e
      ? mul(mul(beta[open], table.blocks[block]), gadget) : F(0);
    F position_w = index < z ? mul(mul(beta[0], table.positions[slot]), gadget) : F(0);
    F correction = add(ONE, table.alpha[64]);
    for (uint k = 0; k < 64; ++k) {
      if (index < z) {
        F coeff = sub(F(0), add(mul(gadget, kappa), mul(position_w, table.alpha[k])));
        if (p.norm) {
          F eta = F(terminal[16], terminal[17], terminal[18], terminal[19]);
          uint physical = slot * 64 + k;
          F eq = equality_stage1_bit(stage1, physical, 0, p.rounds);
          coeff = add(coeff, mul(mul(gadget, eta), eq));
        }
        linear[index + k] = coeff;
      } else {
        F inner = eq_axis(point, k, 64);
        linear[index + k] = add(add(kappa, mul(c_scale, kappa_c)), mul(block_w, inner));
      }
      uint j = 63 - k;
      kappa = sub(mul(alpha, kappa), mul(correction, reduced_key(setup, slot, width, rows, weights, 64, j)));
      kappa_c = sub(mul(alpha, kappa_c), mul(correction, c[j]));
    }
    return;
  }

  uint base = z + e + t;
  uint row = d + 1, map = 32;
  for (uint layer = 0; layer < 2; ++layer, map /= 2, row += 2) {
    for (uint side = 0; side < 2; ++side) {
      uint image = layer ? 32u : side ? 64u : 64u * p.rank_b;
      uint prior_row = layer ? d + 1 + side : side ? d : b;
      uint prior_ring = layer ? 32u : 64u;
      uint end = base + 128 * image;
      for (uint j = 0; j < 64 && index + j >= base && index + j < end; j += map) {
        uint relative = index + j - base, key = relative / map;
        F x = F(0);
        for (uint k = map; k > 0; --k)
          x = add(mul(x, alpha), setup[key * map + k - 1]);
        F correction = add(ONE, table.alpha[map]);
        for (uint k = 0; k < map; ++k) {
          uint addr = relative + k, power = addr / image, source = addr % image;
          F rec = mul(beta[prior_row + source / prior_ring],
                      mul(table.binary[power], table.alpha[source % prior_ring]));
          linear[index + j + k] = sub(mul(beta[row + side], x), rec);
          x = sub(mul(alpha, x), mul(correction, setup[key * map + map - 1 - k]));
        }
      }
      base = end;
    }
  }
}

kernel void reduced_quadratic(device const uint *range [[buffer(0)]],
                               device const uint *terminal [[buffer(1)]],
                               device Stage2Factor *out [[buffer(2)]],
                               constant Residues &p [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
  if (i >= (1u << (p.rounds - 4)))
    return;
  uint body = 64 * (p.positions * p.fold_depth + p.blocks * p.depth * (1 + p.rank_a));
  F rho = F(terminal[8], terminal[9], terminal[10], terminal[11]);
  F mixing = F(terminal[12], terminal[13], terminal[14], terminal[15]);
  F w = p.compressed && 16 * i >= body && 16 * i < p.live ? add(mixing, rho) : mixing;
  out[i] = {F(0), F(0), mul(w, equality_stage1_bit(range, i, 4, p.rounds - 4)), F(0)};
}


// Round-to-nearest quarter period of cos(pi*k/64) at scale 2^48.
constant long selective_cos[33] = {
  281474976710656, 281135927774060, 280119597762857, 278428435105065,
  276066513959654, 273039524401543, 269354758713711, 265021093819447,
  260048969897066, 254450365228604, 248238767343086, 241429140523890,
  234037889758477, 226082821217338, 217583099357370, 208559200753021,
  199032864766430, 189027041175397, 178565834885359, 167674447858562,
  156379118400326, 144707057948671, 132686385519577, 120346059965811,
  107715810212518, 94826063637631, 81707872769660, 68392840479422,
  54913043845964, 41300956880066, 27589372291508, 13811322488556,
  0
};

inline long fixed_cos(uint index) {
  uint k = index & 127u;
  k = min(k, 128u - k);
  return k > 32 ? -selective_cos[64 - k] : selective_cos[k];
}

inline ulong2 square_wide(ulong value) {
  ulong lo = uint(value), hi = value >> 32;
  ulong cross = 2 * lo * hi, low = lo * lo, sum = low + (cross << 32);
  return ulong2(sum, hi * hi + (cross >> 32) + ulong(sum < low));
}

kernel void selective_candidates(device const uint *message [[buffer(0)]],
                                 device const uint4 *choose [[buffer(1)]],
                                 device int *candidates [[buffer(2)]],
                                 device uint *admitted [[buffer(3)]],
                                 uint candidate [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
  threadgroup int c[42];
  threadgroup uint valid;
  if (!lane) {
    int decoded[42];
    valid = decode_recursive_coin<11, 89>(message, choose, candidate, decoded);
    if (valid)
      for (uint j = 0; j < 42; ++j)
        c[j] = decoded[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!valid) {
    if (!lane)
      admitted[candidate] = 0;
    return;
  }
  long re = 0, im = 0;
  for (uint j = 0; j < 42; ++j) {
    uint abs_code = uint(abs(c[j])) - 1, angle = (2 * lane + 1) * (abs_code % 64);
    long scale = (c[j] < 0 ? -1L : 1L) * long(1 + abs_code / 64);
    re += scale * fixed_cos(angle);
    im += scale * fixed_cos(32 + 128 - (angle & 127u));
  }
  // A coordinate error of one unit times the exact L1 norm of the shell.
  ulong2 a = square_wide(ulong(abs(re)) + 53);
  ulong2 b = square_wide(ulong(abs(im)) + 53);
  ulong low = a.x + b.x;
  ulong high = a.y + b.y + ulong(low < a.x);
  constexpr ulong bound = 324ul << 32;
  bool pass = high < bound || (high == bound && low == 0);
  bool accepted = simd_all(pass);
  if (accepted) {
    for (uint j = lane; j < 42; j += 32)
      candidates[42 * candidate + j] = c[j];
  }
  if (!lane)
    admitted[candidate] = uint(accepted);
}

kernel void selective_coins(device const int *candidates [[buffer(0)]],
                            device const uint *admitted [[buffer(1)]],
                            device int *out [[buffer(2)]],
                            device uint *control [[buffer(3)]],
                            constant uint2 &dims [[buffer(4)]],
                            uint lane [[thread_index_in_threadgroup]]) {
  uint found = 0;
  for (uint i = 0; i < dims.x && found < dims.y; ++i) {
    if (admitted[i]) {
      for (uint j = lane; j < 42; j += 32)
        out[42 * found + j] = candidates[42 * i + j];
      ++found;
    }
  }
  if (!lane && found != dims.y && !control[0])
    control[0] = 1;
}


inline int physical_z(device const uint *digits, uint index, uint depth, uint basis) {
  uint slot = (index / 64) * 64 * depth + index % 64;
  int value = 0;
  for (uint k = depth; k > 0; --k)
    value = value * int(1u << basis) + int(char(read_byte(digits, slot + (k - 1) * 64)));
  return value;
}

struct NormHeader { uint coefficients, depth, basis, words, cap_lo, cap_hi; };
kernel void norm_start(device const uint *digits [[buffer(0)]],
                       device ulong *transcript [[buffer(1)]],
                       device uint *control [[buffer(2)]],
                       device uint *header [[buffer(3)]],
                       constant NormHeader &p [[buffer(4)]],
                       uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  ulong sum = 0;
  for (uint i = lane; i < p.coefficients; i += 128) {
    long z = physical_z(digits, i, p.depth, p.basis);
    sum += ulong(z * z);
  }
  threadgroup ulong sums[128];
  sums[lane] = sum;
  for (uint stride = 64; stride; stride >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < stride)
      sums[lane] += sums[lane + stride];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong total = sums[0];
  if (total > ((ulong(p.cap_hi) << 32) | p.cap_lo)) {
    if (!lane)
      control[0] = 6;
    return;
  }
  device ulong *state = transcript + p.words;
  Duplex s = range_duplex(state);
  s.put(total);
  s.put(0);
  threadgroup uint best[4];
  uint nonce = find_work(s, 1, lane, best);
  if (!lane) {
    F merge;
    if (nonce == ~0u || !draw_field(s, merge)) {
      control[0] = 4;
      return;
    }
    header[0] = uint(total);
    header[1] = uint(total >> 32);
    header[2] = header[3] = 0;
    header[4] = nonce;
    for (uint k = 0; k < 4; ++k) {
      header[5 + k] = merge[k];
      header[9 + k] = ONE[k];
    }
    save_range_duplex(s, state);
  }
}

struct NormRound {
  uint round, rounds, live, count, groups, words, coefficients, depth, basis, ring, wide;
};

inline F norm_anchor(device const uint *point, constant NormRound &p) {
  return p.wide ? read_range_challenge(point, p.round)
                : range_tau((device const F *)point, p.rounds, p.ring, p.round);
}

kernel void norm_coefficients(device const uint *digits [[buffer(0)]],
                              device F *image [[buffer(1)]],
                              device F *z [[buffer(2)]],
                              device F *partial [[buffer(3)]],
                              constant NormRound &p [[buffer(4)]],
                              device const F *weights [[buffer(5)]],
                              device const uint *rounds [[buffer(6)]],
                              device const F *leaf [[buffer(7)]],
                              device const uint *anchor [[buffer(8)]],
                              device const uint *header [[buffer(9)]],
                              uint i [[thread_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint group [[threadgroup_position_in_grid]]) {
  F q[6] = {};
  if (i < p.count) {
    F a[2], b[2] = {};
    uint base = 2 * i << p.round;
    uint step = 1u << p.round;
    F r = p.round ? read_range_challenge(rounds, p.round - 1) : F(0);
    for (uint side = 0; side < 2; ++side) {
      uint cell = base + side * step;
      if (!p.round) {
        a[side] = range_image(digits, cell, p.live);
        if (cell < p.coefficients)
          b[side] = integer(physical_z(digits, cell, p.depth, p.basis));
      } else if (p.round == 1) {
        a[side] = lerp(range_image(digits, cell, p.live), range_image(digits, cell + 1, p.live), r);
        image[cell / 2] = a[side];
        if (cell < p.coefficients) {
          b[side] = lerp(integer(physical_z(digits, cell, p.depth, p.basis)),
                         integer(physical_z(digits, cell + 1, p.depth, p.basis)), r);
          z[cell / 2] = b[side];
        }
      } else {
        a[side] = lerp(image[cell / 2], image[cell / 2 + step / 4], r);
        image[cell / 2] = a[side];
        if (cell < p.coefficients) {
          F hi = cell + step / 2 < p.coefficients ? z[cell / 2 + step / 4] : F(0);
          b[side] = lerp(z[cell / 2], hi, r);
          z[cell / 2] = b[side];
        }
      }
    }
    F delta = sub(a[1], a[0]);
    F a2 = mul(a[0], a[0]), d2 = mul(delta, delta);
    F v0 = leaf[4];
    for (uint j = 4; j > 0; --j)
      v0 = add(mul(v0, a[0]), leaf[j - 1]);
    F a4 = add(add(a[0], a[0]), add(a[0], a[0]));
    F v1 = mul(delta, add(add(mul(leaf[4], mul(a4, a2)), mul(leaf[3], mul(integer(3), a2))),
                          add(mul(leaf[2], add(a[0], a[0])), leaf[1])));
    F v2 = mul(d2, add(add(mul(leaf[4], mul(integer(6), a2)),
                          mul(leaf[3], mul(integer(3), a[0]))), leaf[2]));
    F v3 = mul(mul(d2, delta), add(mul(leaf[4], a4), leaf[3]));
    F v4 = mul(leaf[4], mul(d2, d2));
    F poly[5] = {v0, v1, v2, v3, v4};
    uint bits = p.rounds - p.round - 1, offset = 0;
    for (uint j = 0; j < bits; ++j)
      offset += table_size(j);
    uint low = 1u << (bits / 2);
    F prefix = F(header[9], header[10], header[11], header[12]);
    F eq = mul(prefix, mul(weights[offset + (i & (low - 1))], weights[offset + low + i / low]));
    F tau = norm_anchor(anchor, p);
    F eq0 = sub(ONE, tau), eq1 = sub(tau, eq0);
    q[0] = mul(eq, mul(eq0, poly[0]));
    for (uint j = 2; j <= 4; ++j)
      q[j] = mul(eq, add(mul(eq0, poly[j]), mul(eq1, poly[j - 1])));
    q[5] = mul(eq, mul(eq1, poly[4]));
    F gamma = F(header[5], header[6], header[7], header[8]);
    F diff = sub(b[1], b[0]);
    q[0] = add(q[0], mul(gamma, mul(b[0], b[0])));
    q[2] = add(q[2], mul(gamma, mul(diff, diff)));
  }
  threadgroup F cache[4];
  for (uint j = 0; j < 5; ++j) {
    F sum = reduce(q[j ? j + 1 : 0], cache, lane);
    if (!lane)
      partial[5 * group + j] = sum;
  }
}

kernel void norm_advance(device const F *partial [[buffer(0)]],
                         device uint *rounds [[buffer(1)]],
                         device ulong *transcript [[buffer(2)]],
                         device uint *control [[buffer(3)]],
                         constant NormRound &p [[buffer(4)]],
                         device uint *records [[buffer(5)]],
                         device const uint *anchor [[buffer(6)]],
                         device uint *header [[buffer(7)]],
                         uint lane [[thread_index_in_threadgroup]]) {
  if (control[0])
    return;
  threadgroup F cache[4], coeffs[5];
  for (uint j = 0; j < 5; ++j) {
    F value = F(0);
    for (uint k = lane; k < p.groups; k += 128)
      value = add(value, partial[5 * k + j]);
    F sum = reduce(value, cache, lane);
    if (!lane)
      coeffs[j] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device ulong *state = transcript + p.words;
  Duplex s = range_duplex(state);
  for (uint j = 0; j < 5; ++j)
    put_field(s, coeffs[j]);
  threadgroup uint best[4];
  uint nonce = find_work(s, 3, lane, best);
  if (!lane) {
    F r;
    if (nonce == ~0u || !draw_field(s, r)) {
      control[0] = 4;
      return;
    }
    uint pos = 21 * p.round;
    for (uint j = 0; j < 20; ++j)
      records[pos + j] = coeffs[j / 4][j % 4];
    records[pos + 20] = nonce;
    F prefix = F(header[9], header[10], header[11], header[12]);
    F tau = norm_anchor(anchor, p);
    prefix = mul(prefix, lerp(sub(ONE, tau), tau, r));
    for (uint j = 0; j < 4; ++j) {
      rounds[pos + 17 + j] = r[j];
      header[9 + j] = prefix[j];
    }
    save_range_duplex(s, state);
  }
}


kernel void terminal_binding(device const uint *fields [[buffer(0)]],
                              device uint *bound [[buffer(1)]],
                              constant uint2 &p [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < p.x) {
    bound[i] = fields[i];
  } else if (i == p.x) {
    ulong state[25] = {0x63702d6174696b61ul, 0x2d646c6569662f73ul, 0x762f747365676964ul, 0x38ul};
    uint lane = 4;
    for (uint j = p.x; j < p.y; j += 2) {
      state[lane++] ^= ulong(fields[j]) | (ulong(fields[j + 1]) << 32);
      if (lane == 17) {
        keccak(state);
        lane = 0;
      }
    }
    state[lane] ^= 6ul;
    state[16] ^= 0x8000000000000000ul;
    keccak(state);
    for (uint j = 0; j < 4; ++j) {
      bound[p.x + 2 * j] = uint(state[j]);
      bound[p.x + 2 * j + 1] = uint(state[j] >> 32);
    }
  }
}

// Qwen3 forward arithmetic uses Q14 activations and nearest rounding,
// with signed ties rounded away from zero.
inline long qwen_round(long x, long d) {
  return x < 0 ? -((-x + d / 2) / d) : (x + d / 2) / d;
}

inline int qwen_checked(long x, device atomic_uint *status) {
  if (x < -268435455L || x > 268435455L) {
    atomic_store_explicit(status, 1u, memory_order_relaxed);
    return 0;
  }
  return int(x);
}

kernel void qwen_embedding(device const short *weights [[buffer(0)]],
                           device const uint *ids [[buffer(1)]],
                           device int *out [[buffer(2)]],
                           constant uint &rows [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
  if (i < 1024 * rows)
    out[i] = int(weights[1024 * ids[i / 1024] + i % 1024]);
}

struct QwenProjection { uint rows, input, output, residues; };
kernel void qwen_project(device const int *input [[buffer(0)]],
                         device const short *weights [[buffer(1)]],
                         device int *out [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         constant QwenProjection &p [[buffer(4)]],
                         device int *remainder [[buffer(5)]],
                         uint tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  uint columns = (p.output + 15) / 16;
  uint row_start = 8 * (tile / columns), col_start = 16 * (tile % columns);
  uint r = lane / 16, c = lane % 16;
  threadgroup int x[128];
  threadgroup short w[256];
  long accumulator = 0;
  for (uint start = 0; start < p.input; start += 16) {
    x[lane] = row_start + r < p.rows ? input[(row_start + r) * p.input + start + c] : 0;
    w[lane] = weights[(col_start + r) * p.input + start + c];
    w[lane + 128] = weights[(col_start + r + 8) * p.input + start + c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 16; ++j)
      accumulator += long(x[16 * r + j]) * w[16 * c + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row_start + r < p.rows) {
    uint i = (row_start + r) * p.output + col_start + c;
    int rounded = qwen_checked(qwen_round(accumulator, 16384), status);
    if (p.residues != 2)
      out[i] = rounded;
    if (p.residues)
      remainder[i] = int(accumulator - long(rounded) * 16384);
  }
}

inline ulong qwen_sqrt(ulong x) {
  ulong y = 0, bit = 1ul << 62;
  while (bit > x)
    bit >>= 2;
  for (; bit; bit >>= 2) {
    ulong next = y + bit;
    y >>= 1;
    if (x >= next) {
      x -= next;
      y += bit;
    }
  }
  return y;
}

kernel void qwen_rms(device const int *input [[buffer(0)]],
                     device const int *weights [[buffer(1)]],
                     device int *out [[buffer(2)]],
                     device atomic_uint *status [[buffer(3)]],
                     constant uint &width [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
  ulong whole = 0, remainder = 0;
  for (uint j = lane; j < width; j += 128) {
    long x = input[row * width + j];
    ulong square = ulong(x * x);
    whole += square >> ctz(width);
    remainder += square & (width - 1);
  }
  for (uint k = 16; k > 0; k /= 2) {
    whole += shuffle_word(whole, k);
    remainder += shuffle_word(remainder, k);
  }
  threadgroup ulong2 partial[4];
  threadgroup long denominator;
  if (lane % 32 == 0)
    partial[lane / 32] = ulong2(whole, remainder);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ulong2 sum = partial[0] + partial[1] + partial[2] + partial[3];
    denominator = long(qwen_sqrt(sum.x + (sum.y + width / 2) / width + 268));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = lane; j < width; j += 128) {
    uint id = row * width + j;
    out[id] = qwen_checked(qwen_round(long(input[id]) * weights[j], denominator), status);
  }
}

kernel void qwen_rope(device int *values [[buffer(0)]],
                      device const int *rope [[buffer(1)]],
                      device atomic_uint *status [[buffer(2)]],
                      device int *snapshot [[buffer(3)]],
                      constant uint4 &dims [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= dims.x * dims.y * 64)
    return;
  uint head = i / 64, c = i % 64, pos = dims.w + head / dims.y;
  uint off = head * 128 + c;
  long x = values[off], y = values[off + 64], ca = rope[128 * pos + 2 * c], sa = rope[128 * pos + 2 * c + 1];
  if (dims.z) {
    snapshot[off] = int(x);
    snapshot[off + 64] = int(y);
  }
  values[off] = qwen_checked(qwen_round(x * ca - y * sa, 16384), status);
  values[off + 64] = qwen_checked(qwen_round(y * ca + x * sa, 16384), status);
}

kernel void qwen_scores(device const int *q [[buffer(0)]],
                        device const int *k [[buffer(1)]],
                        device int *score [[buffer(2)]],
                        device atomic_uint *status [[buffer(3)]],
                        constant uint2 &shape [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
  uint id = 4 * group + simd;
  uint n = shape.x, queries = shape.y ? 1 : n;
  if (id >= 16 * n * queries)
    return;
  uint key = id % n, query = id / (16 * n), head = (id / n) % 16;
  uint row = shape.y ? n - 1 : query;
  if (key > row)
    return;
  uint qo = (16 * query + head) * 128, ko = (8 * key + head / 2) * 128;
  long sum = 0;
  for (uint j = lane; j < 128; j += 32)
    sum += long(q[qo + j]) * k[ko + j];
  for (uint step = 16; step > 0; step /= 2)
    sum += long(shuffle_word(ulong(sum), step));
  if (!lane) {
    uint start = shape.y ? head * n : (8 * row + head) * (row + 1);
    score[start + key] = qwen_checked(qwen_round(qwen_round(sum, 16384) * 1448, 16384), status);
  }
}

kernel void qwen_attention(device const int *scores [[buffer(0)]],
                           device const int *values [[buffer(1)]],
                           device const uint *table [[buffer(2)]],
                           device int *out [[buffer(3)]],
                           constant uint2 &shape [[buffer(4)]],
                           device atomic_uint *status [[buffer(5)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
  uint row = shape.y ? shape.x - 1 : group / 16, head = group % 16;
  uint start = shape.y ? head * shape.x : (8 * row + head) * (row + 1);
  int peak = INT_MIN;
  for (uint key = lane; key <= row; key += 128)
    peak = max(peak, scores[start + key]);
  threadgroup int peaks[4];
  int p = simd_max(peak);
  if (lane % 32 == 0)
    peaks[lane / 32] = p;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  threadgroup uint weights[2048];
  ulong sum = 0;
  for (uint key = lane; key <= row; key += 128) {
    uint gap = uint(peak - scores[start + key]);
    uint index = (gap + 32) / 64;
    uint weight = index < 4096 ? table[index] : 0;
    weights[key] = weight;
    sum += weight;
  }
  for (uint step = 16; step > 0; step /= 2)
    sum += shuffle_word(sum, step);
  threadgroup ulong totals[4];
  if (lane % 32 == 0)
    totals[lane / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long weighted = 0;
  for (uint key = 0; key <= row; ++key)
    weighted += long(values[(8 * key + head / 2) * 128 + lane]) * weights[key];
  out[group * 128 + lane] = qwen_checked(qwen_round(weighted, long(totals[0] + totals[1] + totals[2] + totals[3])), status);
}

kernel void qwen_residual(device const int *a [[buffer(0)]],
                          device const int *b [[buffer(1)]],
                          device int *out [[buffer(2)]],
                          device atomic_uint *status [[buffer(3)]],
                          constant uint &n [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
  if (i < n)
    out[i] = qwen_checked(long(a[i]) + b[i], status);
}

kernel void qwen_mlp(device int *gate [[buffer(0)]],
                     device const int *up [[buffer(1)]],
                     device const int *silu [[buffer(2)]],
                     device atomic_uint *status [[buffer(3)]],
                     constant packed_uint3 &p [[buffer(4)]],
                    device int *raw [[buffer(5)]],
                    device int *silu_row [[buffer(6)]],
                     uint i [[thread_position_in_grid]]) {
  if (i >= p.x)
    return;
  int x = gate[i];
  int index = int(qwen_round(x, 64));
  int mapped = index < -4096 ? 0 : index > 4096 ? x : silu[index + 4096];
  if (p.z && i >= p.y) {
    raw[i - p.y] = x;
    silu_row[i - p.y] = mapped;
  }
  gate[i] = qwen_checked(qwen_round(long(mapped) * up[i], 16384), status);
}

kernel void qwen_head(device const int *hidden [[buffer(0)]],
                      device const short *weights [[buffer(1)]],
                      device uint *candidates [[buffer(2)]],
                      device const uint *rows [[buffer(3)]],
                      constant Head &h [[buffer(4)]],
                      uint tile [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
  uint row = rows[tile / h.tiles], begin = 32 * (tile % h.tiles);
  Candidate candidate = none();
  for (uint id = begin + simd; id < min(h.vocabulary, begin + 32); id += 4) {
    long score = 0;
    for (uint j = lane; j < h.width; j += 32)
      score += long(hidden[row * h.width + j]) * weights[id * h.width + j];
    for (uint step = 16; step > 0; step /= 2)
      score += long(shuffle_word(ulong(score), step));
    if (!lane) {
      score = qwen_round(score, 16384);
      candidate = best(candidate, {{ulong(score), score < 0 ? -1l : 0l}, id});
    }
  }
  threadgroup Candidate partial[4];
  if (!lane)
    partial[simd] = candidate;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane && !simd) {
    for (uint i = 1; i < 4; ++i)
      candidate = best(candidate, partial[i]);
    device uint *out = candidates + 5 * tile;
    out[0] = uint(candidate.score.low);
    out[1] = uint(candidate.score.low >> 32);
    out[2] = uint(candidate.score.high);
    out[3] = uint(ulong(candidate.score.high) >> 32);
    out[4] = candidate.token;
  }
}

inline F scale_small(F x, int y) {
  uint magnitude = y < 0 ? 0u - uint(y) : uint(y);
  F product;
  ulong excess = 0;
  for (uint j = 0; j < 4; ++j) {
    excess += ulong(x[j]) * magnitude;
    product[j] = uint(excess);
    excess >>= 32;
  }
  ulong folded = excess * C;
  product = add(product, F(uint(folded), uint(folded >> 32), 0, 0));
  return y < 0 ? sub(F(0), product) : product;
}

struct ProjectionAxis { uint width, rows, index, narrow; };
kernel void projection_axis(device const int *source [[buffer(0)]],
                             device const F *eq [[buffer(1)]],
                             device F *out [[buffer(2)]],
                             constant ProjectionAxis &p [[buffer(4)]],
                             uint column [[thread_position_in_grid]]) {
  F value = F(0);
  for (uint row = 0; row < p.rows; ++row) {
    uint offset = row * p.width + column;
    int x = p.narrow ? int(((device const short *)source)[offset]) : source[offset];
    value = add(value, scale_small(eq[row], x));
  }
  out[p.index * p.width + column] = value;
}

kernel void projection_claims(device const int *rounded [[buffer(0)]],
                               device const int *input [[buffer(1)]],
                               device const F *tokens [[buffer(2)]],
                               device const F *channels [[buffer(3)]],
                               constant uint4 &p [[buffer(4)]],
                               device const F *matrix [[buffer(5)]],
                               device F *parts [[buffer(6)]],
                               uint i [[thread_position_in_grid]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
  uint rows = p.x, width = p.y, projection = p.z;
  uint padded = rows == 1 ? 1 : 1u << (32u - clz(rows - 1u));
  device const F *anchor = tokens + projection * padded;
  F y = F(0), raw = F(0);
  uint live = projection ? rows : 1;
  if (i < live * width) {
    uint token = projection ? i / width : rows - 1;
    y = mul(anchor[token], scale_small(channels[i % width], rounded[i]));
  }
  if (i < live * 1024) {
    uint token = projection ? i / 1024 : rows - 1;
    raw = mul(anchor[token], scale_small(matrix[projection * 1024 + i % 1024],
                                         input[token * 1024 + i % 1024]));
  }
  threadgroup F cache[4];
  y = reduce(y, cache, lane);
  raw = reduce(raw, cache, lane);
  if (!lane) {
    uint at = 2 * (projection * p.w + group);
    parts[at] = y;
    parts[at + 1] = raw;
  }
}

kernel void projection_mix(device const F *weights [[buffer(0)]],
                            device const F *beta [[buffer(1)]],
                            device F *out [[buffer(2)]],
                            constant uint2 &p [[buffer(4)]],
                            uint column [[thread_position_in_grid]]) {
  F value = F(0);
  for (uint j = 0; j < p.y; ++j)
    value = add(value, mul(beta[j], weights[j * p.x + column]));
  out[column] = value;
}

struct ProjectionRound { uint round, count, groups, terms; };
kernel void projection_round(device const F *x [[buffer(0)]],
                              device const F *y [[buffer(1)]],
                              device F *out [[buffer(2)]],
                              constant ProjectionRound &p [[buffer(4)]],
                              uint i [[thread_position_in_grid]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  F constant_term = F(0), square = F(0);
  if (i < p.count) {
    uint a = (2 * i) << p.round, b = (2 * i + 1) << p.round;
    a *= p.terms;
    b *= p.terms;
    for (uint j = 0; j < p.terms; ++j) {
      constant_term = add(constant_term, mul(x[a + j], y[a + j]));
      square = add(square, mul(sub(x[b + j], x[a + j]), sub(y[b + j], y[a + j])));
    }
  }
  threadgroup F cache[4];
  constant_term = reduce(constant_term, cache, lane);
  square = reduce(square, cache, lane);
  if (!lane) {
    out[2 * group] = constant_term;
    out[2 * group + 1] = square;
  }
}

kernel void projection_challenge(device const F *partial [[buffer(0)]],
                                  device ulong *duplex [[buffer(1)]],
                                  device F *proof [[buffer(2)]],
                                  device uint *status [[buffer(3)]],
                                  constant ProjectionRound &p [[buffer(4)]],
                                  device ulong *next [[buffer(5)]],
                                  uint lane [[thread_index_in_threadgroup]]) {
  if (lane != 0 || status[0])
    return;
  F a = F(0), b = F(0), r;
  for (uint j = 0; j < p.groups; ++j) {
    a = add(a, partial[2 * j]);
    b = add(b, partial[2 * j + 1]);
  }
  Duplex s = range_duplex(duplex);
  put_field(s, a);
  put_field(s, b);
  if (!draw_field(s, r)) {
    status[0] = 1;
    return;
  }
  proof[2 * p.round] = a;
  proof[2 * p.round + 1] = b;
  save_range_duplex(s, duplex);
  // Additional scratch at the end of the unchanged 27-word duplex state.
  next[0] = duplex[27] = (ulong(r.y) << 32) | r.x;
  next[1] = duplex[28] = (ulong(r.w) << 32) | r.z;
}

kernel void projection_bind(device F *x [[buffer(0)]],
                             device F *y [[buffer(1)]],
                             device const ulong *duplex [[buffer(2)]],
                             constant ProjectionRound &p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.count)
    return;
  uint a = (2 * i) << p.round, b = (2 * i + 1) << p.round;
  F r = pair_words(duplex[27], duplex[28]);
  a *= p.terms;
  b *= p.terms;
  for (uint j = 0; j < p.terms; ++j) {
    x[a + j] = lerp(x[a + j], x[b + j], r);
    y[a + j] = lerp(y[a + j], y[b + j], r);
  }
}

kernel void projection_begin(device const ulong *preamble [[buffer(0)]],
                              device const F *claims [[buffer(1)]],
                              device F *beta [[buffer(2)]],
                              device ulong *duplex [[buffer(3)]],
                              constant uint2 &shape [[buffer(4)]],
                              device uint *status [[buffer(5)]]) {
  if (status[0])
    return;
  Duplex s = {};
  s.squeezed = 17;
  for (uint i = 0; i < shape.x; ++i)
    s.put(preamble[i]);
  if (shape.y >= 2) {
    for (uint i = 0; i < shape.y; ++i)
      put_field(s, claims[i]);
  } else if (shape.y == 1)
    for (uint part = 0; part < 2; ++part)
      for (uint projection = 0; projection < 3; ++projection)
        put_field(s, claims[2 * projection + part]);
  uint accepted = 0;
  for (uint trial = 0; trial < 4; ++trial) {
    ulong lo = s.take(), hi = s.take();
    if ((hi != ~0ul || lo < 0xffffffff00005809ul) && accepted < 3)
      beta[accepted++] = pair_words(lo, hi);
  }
  if (accepted != 3) {
    status[0] = 1;
    return;
  }
  save_range_duplex(s, duplex);
}

// The K16 index is the fastest axis. Each word contains four addresses
// from the same digit column, preserving the PCS polynomial order.
inline uint remainder_address(int residue, uint digit) {
  uint biased = uint(residue + 8192);
  uint increment = uint(biased == 16384);
  uint body = biased - increment;
  return digit == 3 ? (body >> 12) | (increment << 2) : (body >> (4 * digit)) & 15;
}

kernel void pack_qkv_remainders(device const int *q [[buffer(0)]],
                                device const int *k [[buffer(1)]],
                                device const int *v [[buffer(2)]],
                                device uint *packed [[buffer(3)]],
                                constant packed_uint3 &p [[buffer(4)]],
                                uint word [[thread_position_in_grid]]) {
  constexpr uint rows = 4096;
  uint column = word / (rows / 4);
  if (column >= 47)
    return;
  uint item = (word % (rows / 4)) * 4;
  uint tile = p.z * 11 + column / 4;
  uint q_tiles = (p.x + rows - 1) / rows, kv_tiles = (p.y + rows - 1) / rows;
  uint limit = 0;
  device const int *source = q;
  if (column < 44) {
    if (tile < q_tiles) {
      limit = p.x;
    } else if (tile < q_tiles + kv_tiles) {
      tile -= q_tiles;
      source = k;
      limit = p.y;
    } else if (tile < q_tiles + 2 * kv_tiles) {
      tile -= q_tiles + kv_tiles;
      source = v;
      limit = p.y;
    }
  }
  item += tile * rows;
  uint result = 0;
  for (uint j = 0; j < 4; ++j) {
    uint address = item + j < limit
        ? remainder_address(source[item + j], column % 4)
        : 16;
    result |= address << (8 * j);
  }
  packed[word] = result;
}

kernel void remainder_operands(device const int *q [[buffer(0)]],
                               device const int *k [[buffer(1)]],
                               device const int *v [[buffer(2)]],
                               device const F *factors [[buffer(3)]],
                               constant uint &tokens [[buffer(4)]],
                               device const F *beta [[buffer(5)]],
                               device F *digits [[buffer(6)]],
                               device F *weights [[buffer(7)]],
                               uint index [[thread_position_in_grid]]) {
  constexpr uint rows = 4096;
  uint projection = index / rows, row = index % rows;
  if (projection >= 4)
    return;
  uint q_tiles = (tokens + 1) / 2, kv_tiles = (tokens + 3) / 4;
  if (projection == 3) {
    uint tiles = q_tiles + 2 * kv_tiles;
    device const F *row_weights = factors + 3 * rows + tiles;
    device const F *coefficients = row_weights + rows;
    F sum[16] = {};
    for (uint tile = 0; tile < tiles; ++tile) {
      uint i = tile;
      device const int *data = q;
      uint width = 2048;
      if (i >= q_tiles) {
        i -= q_tiles;
        data = i < kv_tiles ? k : v;
        i %= kv_tiles;
        width = 1024;
      }
      uint index = i * rows + row;
      if (index >= tokens * width)
        continue;
      int residue = data[index];
      uint col = (tile / 11) * 47 + 4 * (tile % 11);
      for (uint d = 0; d < 4; ++d) {
        uint address = remainder_address(residue, d);
        sum[address] = add(sum[address], coefficients[col + d]);
      }
    }
    for (uint address = 0; address < 16; ++address) {
      uint cell = (16 * row + address) * 7 + 6;
      digits[cell] = sum[address];
      weights[cell] = row_weights[row];
    }
    return;
  }
  uint tiles = projection == 0 ? q_tiles : kv_tiles;
  device const F *high = factors + 3 * rows +
      (projection == 0 ? 0 : q_tiles + (projection - 1) * kv_tiles);
  device const int *remainders = projection == 0 ? q : (projection == 1 ? k : v);
  uint live = tokens * (projection == 0 ? 2048 : 1024);
  F sum[16] = {}, top[16] = {};
  for (uint tile = 0; tile < tiles && tile * rows + row < live; ++tile) {
    int residue = remainders[tile * rows + row];
    F h = high[tile];
    for (uint digit = 0; digit < 3; ++digit) {
      uint address = remainder_address(residue, digit);
      sum[address] = add(sum[address], scale_small(h, 1 << (4 * digit)));
    }
    uint upper = remainder_address(residue, 3);
    top[upper] = add(top[upper], h);
  }
  F factor = mul(beta[projection], factors[index]);
  for (uint address = 0; address < 16; ++address) {
    uint cell = (16 * row + address) * 7 + projection;
    digits[cell] = sum[address];
    weights[cell] = scale_small(factor, address);
    digits[cell + 3] = top[address];
    weights[cell + 3] = scale_small(factor, 4096 * (address & 3u) + ((address >> 2) & 1u));
  }
}

kernel void head_contract(device const short *weights [[buffer(0)]],
                          device const F *equality [[buffer(1)]],
                          device F *partial [[buffer(2)]],
                          constant uint &vocab [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  uint tile = group / 8, channel = (group % 8) * 128 + lane;
  uint start = tile * 256, end = min(start + 256, vocab);
  F value = F(0);
  for (uint id = start; id < end; ++id)
    value = add(value, scale_small(equality[id], weights[id * 1024 + channel]));
  partial[tile * 1024 + channel] = value;
}

kernel void head_claims(device const int *hidden [[buffer(0)]],
                        device const short *weights [[buffer(1)]],
                        device const F *partial [[buffer(2)]],
                        device F *matrix [[buffer(3)]],
                        constant packed_uint3 &p [[buffer(4)]],
                        device F *input [[buffer(5)]],
                        device F *claims [[buffer(6)]],
                        uint lane [[thread_index_in_threadgroup]]) {
  F evaluation = F(0), winner = F(0);
  for (uint j = lane; j < 1024; j += 128) {
    F weight = F(0);
    for (uint tile = 0; tile < p.x; ++tile)
      weight = add(weight, partial[tile * 1024 + j]);
    int x = hidden[p.y * 1024 + j];
    int w = weights[p.z * 1024 + j];
    matrix[j] = weight;
    matrix[1024 + j] = integer(w);
    input[j] = integer(x);
    evaluation = add(evaluation, scale_small(weight, x));
    winner = add(winner, scale_small(integer(w), x));
  }
  threadgroup F cache[4];
  evaluation = reduce(evaluation, cache, lane);
  winner = reduce(winner, cache, lane);
  if (!lane) {
    claims[0] = evaluation;
    claims[1] = winner;
  }
}

kernel void norm_claims(device const int *residual [[buffer(0)]],
                        device const int *normalized [[buffer(1)]],
                        device const int *weights [[buffer(2)]],
                        device const F *anchor [[buffer(3)]],
                        constant uint &row [[buffer(4)]],
                        device F *input [[buffer(5)]],
                        device F *matrix [[buffer(6)]],
                        device F *claims [[buffer(7)]],
                        uint lane [[thread_index_in_threadgroup]]) {
  uint offset = row * 1024;
  ulong whole = 0, rest = 0;
  for (uint j = lane; j < 1024; j += 128) {
    long x = residual[offset + j];
    ulong square = ulong(x * x);
    whole += square >> 10;
    rest += square & 1023;
  }
  for (uint step = 16; step > 0; step /= 2) {
    whole += shuffle_word(whole, step);
    rest += shuffle_word(rest, step);
  }
  threadgroup ulong2 partial[4];
  threadgroup long denominator;
  threadgroup F cache[4];
  if (lane % 32 == 0)
    partial[lane / 32] = ulong2(whole, rest);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ulong2 sum = partial[0] + partial[1] + partial[2] + partial[3];
    denominator = long(qwen_sqrt(sum.x + (sum.y + 512) / 1024 + 268));
    ulong upper = sum.x + sum.y / 1024, lower = (upper << 10) | (sum.y & 1023);
    claims[2] = F(uint(lower), uint(lower >> 32), uint(upper >> 54), 0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  F value = F(0), remainder = F(0), known = F(0);
  for (uint j = lane; j < 1024; j += 128) {
    int x = residual[offset + j], y = normalized[offset + j], w = weights[j];
    input[j] = integer(x);
    matrix[j] = scale_small(anchor[j], w);
    matrix[1024 + j] = integer(x);
    matrix[2048 + j] = anchor[1024 + j];
    known = add(known, scale_small(anchor[1024 + j], x));
    value = add(value, scale_small(anchor[j], y));
    int error = int(long(x) * w - denominator * y);
    remainder = add(remainder, scale_small(anchor[j], error));
  }
  value = reduce(value, cache, lane);
  remainder = reduce(remainder, cache, lane);
  known = reduce(known, cache, lane);
  if (!lane) {
    claims[0] = value;
    claims[1] = remainder;
    claims[3] = known;
  }
}

kernel void residual_claims(device const int *before [[buffer(0)]],
                            device const int *after [[buffer(1)]],
                            device const int *projection [[buffer(2)]],
                            device const F *anchor [[buffer(3)]],
                            constant packed_uint3 &p [[buffer(4)]],
                            device F *input [[buffer(5)]],
                            device F *matrix [[buffer(6)]],
                            device F *claims [[buffer(7)]],
                            uint lane [[thread_index_in_threadgroup]]) {
  F parent = F(0), output = F(0), raw = F(0);
  for (uint j = lane; j < 1024; j += 128) {
    uint i = p.x * 1024 + j;
    parent = add(parent, scale_small(anchor[j], before[i]));
    output = add(output, scale_small(anchor[j], after[i]));
  }
  for (uint j = lane; j < p.z; j += 128) {
    if (j < p.y) {
      int x = projection[p.x * p.y + j];
      input[j] = integer(x);
      raw = add(raw, scale_small(matrix[j], x));
    } else {
      input[j] = F(0);
      matrix[j] = F(0);
    }
  }
  threadgroup F cache[4];
  parent = reduce(parent, cache, lane);
  output = reduce(output, cache, lane);
  raw = reduce(raw, cache, lane);
  if (!lane) {
    claims[0] = output;
    claims[1] = parent;
    claims[2] = sub(raw, scale_small(sub(output, parent), 16384));
  }
}

kernel void mlp_operands(device const int *product [[buffer(0)]],
                         device const int *up [[buffer(1)]],
                         device const int *mapped [[buffer(2)]],
                         device const F *anchor [[buffer(3)]],
                         constant uint &row [[buffer(4)]],
                         device F *terms [[buffer(5)]],
                         device F *initial [[buffer(6)]],
                         uint lane [[thread_index_in_threadgroup]]) {
  F out = F(0), remainder = F(0);
  for (uint j = lane; j < 4096; j += 128) {
    bool live = j < 3072;
    int a = live ? mapped[j] : 0, b = live ? up[row * 3072 + j] : 0;
    int g = live ? product[row * 3072 + j] : 0;
    int diff = int(long(a) * b - long(g) * 16384);
    terms[3 * j] = integer(a);
    terms[3 * j + 1] = integer(b);
    terms[3 * j + 2] = anchor[j];
    out = add(out, scale_small(anchor[j], g));
    remainder = add(remainder, scale_small(anchor[j], diff));
  }
  threadgroup F cache[4];
  out = reduce(out, cache, lane);
  remainder = reduce(remainder, cache, lane);
  if (!lane) {
    initial[0] = out;
    initial[1] = remainder;
  }
}

kernel void mlp_round(device const F *terms [[buffer(0)]],
                      device F *partial [[buffer(1)]],
                      constant uint4 &p [[buffer(4)]],
                      uint i [[thread_position_in_grid]],
                      uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
  F c = F(0), quad = F(0), cube = F(0);
  if (i < p.y) {
    uint low = p.w * ((2 * i) << p.x), high = low + p.w * (1u << p.x);
    F a = terms[low], b = terms[low + 1], w = terms[low + 2];
    F da = sub(terms[high], a), db = sub(terms[high + 1], b), dw = sub(terms[high + 2], w);
    F pair_delta = mul(da, db);
    c = mul(mul(a, b), w);
    quad = add(mul(pair_delta, w), mul(add(mul(a, db), mul(b, da)), dw));
    cube = mul(pair_delta, dw);
    if (p.w == 4) {
      c = add(c, mul(a, terms[low + 3]));
      quad = add(quad, mul(da, sub(terms[high + 3], terms[low + 3])));
    }
  }
  threadgroup F cache[4];
  c = reduce(c, cache, lane);
  quad = reduce(quad, cache, lane);
  cube = reduce(cube, cache, lane);
  if (!lane) {
    partial[3 * group] = c;
    partial[3 * group + 1] = quad;
    partial[3 * group + 2] = cube;
  }
}

// A single group derives the challenge and folds the compact 4K domain.
kernel void mlp_bind(device F *terms [[buffer(0)]],
                     device const F *partial [[buffer(1)]],
                     device ulong *duplex [[buffer(2)]],
                     device F *proof [[buffer(3)]],
                     constant uint4 &p [[buffer(4)]],
                     device F *challenges [[buffer(5)]],
                     device atomic_uint *status [[buffer(6)]],
                     uint i [[thread_position_in_grid]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
  // Only dispatch group zero here; all 128 lanes fold with a strided loop.
  if (group != 0)
    return;
  threadgroup F point;
  if (!lane) {
    F c = F(0), q = F(0), k = F(0), r = F(0);
    for (uint g = 0; g < p.z; ++g) {
      c = add(c, partial[3 * g]);
      q = add(q, partial[3 * g + 1]);
      k = add(k, partial[3 * g + 2]);
    }
    Duplex s = range_duplex(duplex);
    put_field(s, c);
    put_field(s, q);
    put_field(s, k);
    if (!draw_field(s, r))
      atomic_store_explicit(status, 1u, memory_order_relaxed);
    save_range_duplex(s, duplex);
    proof[3 * p.x] = c;
    proof[3 * p.x + 1] = q;
    proof[3 * p.x + 2] = k;
    challenges[p.x] = r;
    point = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = i; j < p.y; j += 128) {
    uint low = p.w * ((2 * j) << p.x), high = low + p.w * (1u << p.x);
    for (uint k = 0; k < p.w; ++k)
      terms[low + k] = lerp(terms[low + k], terms[high + k], point);
  }
}

kernel void mlp_equality(device const F *challenges [[buffer(0)]],
                         device F *weights [[buffer(1)]],
                         constant uint &domain [[buffer(4)]],
                         uint j [[thread_position_in_grid]]) {
  if (j < domain)
    weights[j] = eq_axis(challenges, j, domain);
}

kernel void mlp_transition(device const int *hidden [[buffer(0)]],
                           device const int *gate [[buffer(1)]],
                           device const F *eq [[buffer(2)]],
                           device const F *product [[buffer(3)]],
                           constant uint &row [[buffer(4)]],
                           device const F *matrices [[buffer(5)]],
                           device F *input [[buffer(6)]],
                           device F *claims [[buffer(7)]],
                           uint lane [[thread_index_in_threadgroup]]) {
  F gate_value = F(0), raw_gate = F(0), raw_up = F(0);
  for (uint j = lane; j < 3072; j += 128)
    gate_value = add(gate_value, scale_small(eq[j], gate[j]));
  for (uint j = lane; j < 1024; j += 128) {
    int x = hidden[row * 1024 + j];
    input[j] = integer(x);
    raw_gate = add(raw_gate, scale_small(matrices[j], x));
    raw_up = add(raw_up, scale_small(matrices[1024 + j], x));
  }
  threadgroup F cache[4];
  gate_value = reduce(gate_value, cache, lane);
  raw_gate = reduce(raw_gate, cache, lane);
  raw_up = reduce(raw_up, cache, lane);
  if (!lane) {
    claims[0] = gate_value;
    claims[1] = product[1];
    claims[2] = product[0];
    claims[3] = sub(raw_gate, scale_small(gate_value, 16384));
    claims[4] = sub(raw_up, scale_small(product[1], 16384));
  }
}

kernel void model_continue(device const F *claims [[buffer(0)]],
                          device ulong *duplex [[buffer(1)]],
                          device F *beta [[buffer(2)]],
                          device uint *status [[buffer(3)]],
                          constant uint &count [[buffer(4)]]) {
  Duplex s = range_duplex(duplex);
  for (uint j = 0; j < count; ++j)
    put_field(s, claims[j]);
  uint accepted = 0;
  for (uint trial = 0; trial < 4; ++trial) {
    ulong lo = s.take(), hi = s.take();
    if ((hi != ~0ul || lo < 0xffffffff00005809ul) && accepted < 3)
      beta[accepted++] = pair_words(lo, hi);
  }
  if (accepted != 3) {
    status[0] = 1;
    return;
  }
  save_range_duplex(s, duplex);
}

inline F field_inverse(F x) {
  F power = ONE;
  for (int bit = 127; bit >= 0; --bit) {
    power = mul(power, power);
    if (bit >= 32 || ((0x5807u >> bit) & 1u))
      power = mul(power, x);
  }
  return power;
}

inline F attention_inverse(ulong d) {
  return field_inverse(F(uint(d), uint(d >> 32), 0, 0));
}

kernel void attention_scales(device const int *scores [[buffer(0)]],
                              device const uint *table [[buffer(1)]],
                              device const F *factor [[buffer(2)]],
                              device uint *weights [[buffer(3)]],
                              constant uint2 &p [[buffer(4)]],
                              device F *scale [[buffer(5)]],
                              device F *claims [[buffer(6)]],
                              uint head [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  uint row = p.x, keys = p.y, start = head * (row + 1);
  int peak = INT_MIN;
  for (uint key = lane; key <= row; key += 128)
    peak = max(peak, scores[start + key]);
  threadgroup int peaks[4];
  int partial = simd_max(peak);
  if ((lane & 31u) == 0)
    peaks[lane / 32] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
  ulong sum = 0;
  for (uint key = lane; key < keys; key += 128) {
    uint exp = 0;
    if (key <= row) {
      uint index = (uint(peak - scores[start + key]) + 32) / 64;
      exp = index < 4096 ? table[index] : 0;
    }
    weights[head * keys + key] = exp;
    sum += exp;
  }
  for (uint step = 16; step > 0; step /= 2)
    sum += shuffle_word(sum, step);
  threadgroup ulong totals[4];
  if ((lane & 31u) == 0)
    totals[lane / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ulong denominator = totals[0] + totals[1] + totals[2] + totals[3];
    scale[head] = mul(factor[128 + head], attention_inverse(denominator));
    claims[2 + head] = F(uint(denominator), uint(denominator >> 32), 0, 0);
  }
}

kernel void attention_operands(device const uint *weights [[buffer(0)]],
                                device const int *value [[buffer(1)]],
                                device const F *factor [[buffer(2)]],
                                device const F *scale [[buffer(3)]],
                                constant uint2 &p [[buffer(4)]],
                                device F *product [[buffer(5)]],
                                uint j [[thread_position_in_grid]]) {
  if (j >= 16 * p.y)
    return;
  uint head = j / p.y, key = j % p.y;
  F v = F(0);
  if (key < p.x) {
    uint start = (8 * key + head / 2) * 128;
    for (uint c = 0; c < 128; ++c)
      v = add(v, scale_small(factor[c], value[start + c]));
  }
  product[4 * j] = integer(int(weights[j]));
  product[4 * j + 1] = v;
  product[4 * j + 2] = scale[head];
}

kernel void attention_initial(device const int *attention [[buffer(0)]],
                               device const F *product [[buffer(1)]],
                               device const F *factor [[buffer(2)]],
                               device F *claims [[buffer(3)]],
                               constant uint2 &p [[buffer(4)]],
                               uint lane [[thread_index_in_threadgroup]]) {
  F a = F(0), b = F(0);
  for (uint head = 0; head < 16; ++head) {
    int y = attention[head * 128 + lane];
    a = add(a, scale_small(mul(factor[128 + head], factor[lane]), y));
  }
  for (uint j = lane; j < p.y; j += 128)
    b = add(b, mul(mul(product[4 * j], product[4 * j + 1]), product[4 * j + 2]));
  threadgroup F cache[4];
  a = reduce(a, cache, lane);
  b = reduce(b, cache, lane);
  if (!lane) {
    claims[0] = a;
    claims[1] = sub(b, a);
  }
}

kernel void attention_endpoint(device const int *scores [[buffer(0)]],
                                device const F *point [[buffer(1)]],
                                device F *out [[buffer(2)]],
                                constant uint2 &p [[buffer(4)]],
                                uint lane [[thread_index_in_threadgroup]]) {
  uint keys = p.y / 16;
  F sum = F(0);
  for (uint j = lane; j < p.y; j += 128) {
    uint head = j / keys, key = j % keys;
    if (key < p.x)
      sum = add(sum, scale_small(eq_axis(point, j, p.y), scores[head * p.x + key]));
  }
  threadgroup F cache[4];
  sum = reduce(sum, cache, lane);
  if (!lane)
    out[0] = sum;
}

kernel void score_operands(device const int *q [[buffer(0)]],
                            device const int *k [[buffer(1)]],
                            device const F *point [[buffer(2)]],
                            device const F *keys [[buffer(3)]],
                            constant uint2 &p [[buffer(4)]],
                            device F *terms [[buffer(5)]],
                            uint j [[thread_position_in_grid]]) {
  uint head = j / 128, channel = j % 128;
  F key = F(0);
  for (uint i = 0; i <= p.x; ++i)
    key = add(key, scale_small(keys[i], k[(8 * i + head / 2) * 128 + channel]));
  terms[3 * j] = integer(q[head * 128 + channel]);
  terms[3 * j + 1] = key;
  terms[3 * j + 2] = scale_small(eq_axis(point + p.y, head, 16), 1448);
}

kernel void score_transition(device const F *terms [[buffer(0)]],
                              device const F *previous [[buffer(1)]],
                              device const F *score [[buffer(2)]],
                              device F *out [[buffer(3)]],
                              constant uint &domain [[buffer(4)]],
                              uint lane [[thread_index_in_threadgroup]]) {
  F raw = F(0);
  for (uint j = lane; j < domain; j += 128)
    raw = add(raw, mul(mul(terms[3 * j], terms[3 * j + 1]), terms[3 * j + 2]));
  threadgroup F cache[4];
  raw = reduce(raw, cache, lane);
  if (!lane) {
    out[0] = previous[0];
    out[1] = previous[1];
    out[2] = score[0];
    out[3] = sub(raw, scale_small(score[0], 16384 * 16384));
  }
}

kernel void rope_operands(device const int *input [[buffer(0)]],
                           device const int *rope [[buffer(1)]],
                           device const F *factors [[buffer(2)]],
                           device F *x [[buffer(3)]],
                           constant packed_uint3 &p [[buffer(4)]],
                           device F *coeff [[buffer(5)]],
                           device F *partial [[buffer(6)]],
                           uint j [[thread_position_in_grid]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
  uint feature = j % 128, pair = feature % 64, head = j / (128 * p.y);
  uint token = (j / 128) % p.y, position = p.z ? token : p.x;
  F y = F(0), r = F(0);
  x[j] = F(0);
  coeff[j] = F(0);
  if (position <= p.x) {
    uint offset = ((p.z ? position * 8 : 0) + head) * 128;
    int cos = rope[position * 128 + 2 * pair], sin = rope[position * 128 + 2 * pair + 1];
    int v = input[offset + feature], other = input[offset + (feature ^ 64u)];
    bool low = feature < 64;
    long numerator = long(v) * cos + long(other) * (low ? -sin : sin);
    long rounded = qwen_round(numerator, 16384);
    F weight = mul(factors[128 + token], factors[128 + p.y + head]);
    F own = factors[feature], alternate = factors[feature ^ 64u];
    F eq = mul(own, weight);
    x[j] = integer(v);
    coeff[j] = mul(weight, add(scale_small(own, cos), scale_small(alternate, low ? sin : -sin)));
    y = scale_small(eq, int(rounded));
    r = scale_small(eq, int(numerator - rounded * 16384));
  }
  threadgroup F cache[4];
  y = reduce(y, cache, lane);
  r = reduce(r, cache, lane);
  if (!lane) {
    partial[2 * group] = y;
    partial[2 * group + 1] = r;
  }
}

kernel void rope_claims(device const F *partial [[buffer(0)]],
                         device F *claims [[buffer(1)]],
                         constant uint &groups [[buffer(4)]],
                         uint lane [[thread_index_in_threadgroup]]) {
  F y = F(0), r = F(0);
  for (uint j = lane; j < groups; j += 128) {
    y = add(y, partial[2 * j]);
    r = add(r, partial[2 * j + 1]);
  }
  threadgroup F cache[4];
  y = reduce(y, cache, lane);
  r = reduce(r, cache, lane);
  if (!lane) {
    claims[0] = y;
    claims[1] = r;
  }
}

kernel void attention_denominator(device const F *mixing [[buffer(0)]],
                                   device ulong *duplex [[buffer(1)]],
                                   device F *product [[buffer(2)]],
                                   device atomic_uint *status [[buffer(3)]],
                                   constant uint &keys [[buffer(4)]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup F point[4];
  if (!lane) {
    Duplex s = range_duplex(duplex);
    for (uint bit = 0; bit < 4; ++bit) {
      F r = F(0);
      if (!draw_field(s, r))
        atomic_store_explicit(status, 1u, memory_order_relaxed);
      point[bit] = r;
    }
    save_range_duplex(s, duplex);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint head = lane / 8;
  F factor = mixing[0];
  for (uint bit = 0; bit < 4; ++bit)
    factor = mul(factor, (head >> bit) & 1u ? point[bit] : sub(ONE, point[bit]));
  for (uint key = lane % 8; key < keys; key += 8)
    product[4 * (head * keys + key) + 3] = factor;
}

kernel void boolean_copy(device const uint *source [[buffer(0)]],
                          device uint *packed [[buffer(1)]],
                          constant uint2 &p [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
  if (i < p.x)
    packed[p.x * p.y + i] = source[i];
}

kernel void boolean_weights(device const F *anchor [[buffer(0)]],
                             device const F *point [[buffer(1)]],
                             device F *data [[buffer(2)]],
                             constant uint2 &p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
  uint round = p.x, pairs = p.y;
  if (i < 16)
    data[i] = eq_axis(point, i, 1u << min(round, 4u));
  if (!i && round > 3)
    data[16] = point[3];
  if (i >= pairs)
    return;
  F bound = ONE;
  for (uint bit = 0; bit < round; ++bit) {
    F a = anchor[bit], b = point[bit], product = mul(a, b);
    bound = mul(bound, add(sub(sub(ONE, a), b), add(product, product)));
  }
  data[17 + i] = mul(bound, eq_axis(anchor + round + 1, i, pairs));
}

inline F boolean_row(device const uint *packed, device const F *digit_eq,
                     uint column, uint row) {
  uint address = read_byte(packed, column * 4096 + row);
  return address == 16 ? F(0) : digit_eq[address];
}

inline void boolean_endpoints(device const uint *packed, device const F *previous,
                              device const F *digit_eq, uint round, uint pairs,
                              uint column, uint pair, thread F &a, thread F &b) {
  if (round == 4) {
    a = boolean_row(packed, digit_eq, column, 2 * pair);
    b = boolean_row(packed, digit_eq, column, 2 * pair + 1);
  } else {
    uint offset = 2 * (column * pairs + pair);
    a = previous[offset];
    b = previous[offset + 1];
  }
}

kernel void boolean_round(device const uint *packed [[buffer(0)]],
                           device const F *previous [[buffer(1)]],
                           device const F *anchor [[buffer(2)]],
                           device const F *data [[buffer(3)]],
                           constant packed_uint3 &p [[buffer(4)]],
                           device F *out [[buffer(5)]],
                           uint i [[thread_position_in_grid]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
  F c = F(0), q = F(0), k = F(0);
  if (i < p.z) {
    uint round = p.x, pairs = p.y;
    bool packed_round = round < 4;
    uint stride = packed_round ? 4096 : pairs;
    uint column = i / stride, pair = i % stride;
    F a = F(0), b = F(0);
    bool live = true;
    bool upper_address = false;
    if (packed_round) {
      uint address = read_byte(packed, i);
      live = address != 16;
      upper_address = (address & 8u) != 0;
      if (live) {
        F v = data[address];
        bool upper = (address >> round) & 1u;
        a = upper ? F(0) : v;
        b = upper ? v : F(0);
        pair = (16 * pair + address) >> (round + 1);
      }
    } else {
      boolean_endpoints(packed, previous, data, round, pairs, column, pair, a, b);
    }
    if (live) {
      F w = mul(data[17 + pair], anchor[17 + column]);
      F u = anchor[round], e = mul(w, sub(ONE, u)), de = mul(w, sub(add(u, u), ONE));
      F d = sub(b, a), square = mul(d, d);
      c = mul(e, mul(a, sub(a, ONE)));
      q = add(mul(e, square), mul(de, mul(d, sub(add(a, a), ONE))));
      k = mul(de, square);
      uint position = column % 47;
      if (position < 44 && position % 4 == 3) {
        F rho = anchor[16];
        if (round == 3) {
          q = add(q, mul(rho, add(mul(e, d), mul(de, a))));
          k = add(k, mul(rho, mul(de, d)));
        } else if (round > 3 || upper_address) {
          F bit = round > 3 ? data[16] : ONE;
          F scale = mul(rho, bit);
          c = add(c, mul(scale, mul(e, a)));
          q = add(q, mul(scale, mul(de, d)));
        }
      }
    }
  }
  threadgroup F cache[4];
  c = reduce(c, cache, lane);
  q = reduce(q, cache, lane);
  k = reduce(k, cache, lane);
  if (!lane) {
    out[3 * group] = c;
    out[3 * group + 1] = q;
    out[3 * group + 2] = k;
  }
}

kernel void boolean_challenge(device const F *linear [[buffer(0)]],
                               device const F *binary [[buffer(1)]],
                               device ulong *duplex [[buffer(2)]],
                               device F *proof [[buffer(3)]],
                               constant packed_uint3 &p [[buffer(4)]],
                               device F *points [[buffer(5)]],
                               device atomic_uint *status [[buffer(6)]],
                               uint lane [[thread_index_in_threadgroup]]) {
  F c = F(0), q = F(0), k = F(0);
  for (uint i = lane; i < p.y; i += 128) {
    c = add(c, linear[2 * i]);
    q = add(q, linear[2 * i + 1]);
  }
  for (uint i = lane; i < p.z; i += 128) {
    c = add(c, binary[3 * i]);
    q = add(q, binary[3 * i + 1]);
    k = add(k, binary[3 * i + 2]);
  }
  threadgroup F cache[4];
  c = reduce(c, cache, lane);
  q = reduce(q, cache, lane);
  k = reduce(k, cache, lane);
  if (!lane) {
    Duplex s = range_duplex(duplex);
    put_field(s, c);
    put_field(s, q);
    put_field(s, k);
    F r = F(0);
    if (!draw_field(s, r))
      atomic_store_explicit(status, 1u, memory_order_relaxed);
    save_range_duplex(s, duplex);
    proof[3 * p.x] = c;
    proof[3 * p.x + 1] = q;
    proof[3 * p.x + 2] = k;
    points[p.x] = r;
    duplex[27] = (ulong(r.y) << 32) | r.x;
    duplex[28] = (ulong(r.w) << 32) | r.z;
  }
}

kernel void boolean_fold(device const uint *packed [[buffer(0)]],
                          device const F *previous [[buffer(1)]],
                          device const F *data [[buffer(2)]],
                          device const F *points [[buffer(3)]],
                          constant packed_uint3 &p [[buffer(4)]],
                          device F *next [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= p.z)
    return;
  F a, b;
  boolean_endpoints(packed, previous, data, p.x, p.y, i / p.y, i % p.y, a, b);
  next[i] = lerp(a, b, points[p.x]);
}

kernel void head_norm_rows(device const int *raw [[buffer(0)]],
                            device const int *normalized [[buffer(1)]],
                            device const int *weight [[buffer(2)]],
                            device const F *anchor [[buffer(3)]],
                            constant uint4 &p [[buffer(4)]],
                            device F *claims [[buffer(5)]],
                            device uint *divisors [[buffer(6)]],
                            device F *row_claims [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
  uint token = group % p.y, head = group / p.y, width = p.w;
  uint first = (token * p.z + head) * width;
  uint offset = 2 + uint(width == 1024);
  ulong whole = 0, rest = 0;
  if (token < p.x) {
    for (uint c = lane; c < width; c += 128) {
      long x = raw[first + c];
      ulong square = ulong(x*x);
      whole += square / width;
      rest += square % width;
    }
  }
  for (uint k = 16; k; k /= 2) {
    whole += shuffle_word(whole, k);
    rest += shuffle_word(rest, k);
  }
  threadgroup ulong2 partial[4];
  threadgroup long divisor;
  threadgroup F cache[4];
  if (!(lane & 31u)) partial[lane / 32] = ulong2(whole, rest);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ulong2 sum = partial[0] + partial[1] + partial[2] + partial[3];
    ulong high = sum.x + sum.y / width;
    ulong low = high * width + sum.y % width;
    claims[offset + group] = F(uint(low), uint(low >> 32), uint(high >> (64 - ctz(width))), 0);
    divisor = token < p.x ? long(qwen_sqrt(sum.x + (sum.y + width/2)/width + 268)) : 0;
    divisors[group] = uint(divisor);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  F out = F(0), r = F(0);
  if (token < p.x) {
    for (uint c = lane; c < width; c += 128) {
      long x = raw[first+c], y = normalized[first+c];
      out = add(out, scale_small(anchor[c], int(y)));
      r = add(r, scale_small(anchor[c], int(x*weight[c] - divisor*y)));
    }
  }
  out = reduce(out, cache, lane);
  r = reduce(r, cache, lane);
  if (!lane) {
    row_claims[2*group] = mul(out, anchor[width+group]);
    row_claims[2*group+1] = mul(r, anchor[width+group]);
  }
}

kernel void head_norm_claims(device const F *rows [[buffer(0)]],
                              device const F *inverse [[buffer(1)]],
                              device F *claims [[buffer(2)]],
                              constant uint &blocks [[buffer(4)]],
                              uint lane [[thread_index_in_threadgroup]]) {
  F y = F(0), r = F(0);
  for (uint j = lane; j < blocks; j += 128) {
    y = add(y, rows[2 * j]);
    r = add(r, mul(rows[2 * j + 1], inverse[j]));
  }
  threadgroup F cache[4];
  y = reduce(y, cache, lane);
  r = reduce(r, cache, lane);
  if (!lane) {
    claims[0] = y;
    claims[1] = r;
  }
}

kernel void head_norm_operands(device const int *raw [[buffer(0)]],
                                device const int *weight [[buffer(1)]],
                                device const F *anchor [[buffer(2)]],
                                device const F *denominators [[buffer(3)]],
                                constant uint4 &p [[buffer(4)]],
                                device const F *beta [[buffer(5)]],
                                device F *terms [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
  uint token = group % p.y, head = group / p.y;
  threadgroup F factor;
  if (!lane) {
    F weight = beta[0], gamma = beta[1];
    for (uint exponent = group; exponent; exponent >>= 1) {
      if (exponent & 1u)
        weight = mul(weight, gamma);
      gamma = mul(gamma, gamma);
    }
    factor = weight;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = lane; c < p.w; c += 128) {
    uint j = (group * p.w + c) * 4;
    F x = token < p.x ? integer(raw[(token*p.z+head)*p.w+c]) : F(0);
    terms[j] = x;
    terms[j+1] = x;
    terms[j+2] = factor;
    F linear = mul(scale_small(anchor[c], weight[c]), mul(anchor[p.w+group], denominators[group]));
    if (p.w == 1024 && token+1 == p.x)
      linear = add(linear, mul(beta[2], anchor[p.w + p.y*p.z + c]));
    terms[j+3] = linear;
  }
}

kernel void cubic_challenge_parallel(device const F *partial [[buffer(0)]],
                                      device ulong *duplex [[buffer(1)]],
                                      device F *proof [[buffer(2)]],
                                      device F *challenges [[buffer(3)]],
                                      constant uint4 &p [[buffer(4)]],
                                      device atomic_uint *status [[buffer(5)]],
                                      uint lane [[thread_index_in_threadgroup]]) {
  F c = F(0), q = F(0), k = F(0);
  for (uint i = lane; i < p.z; i += 128) {
    c = add(c, partial[3 * i]);
    q = add(q, partial[3 * i + 1]);
    k = add(k, partial[3 * i + 2]);
  }
  threadgroup F cache[4];
  c = reduce(c, cache, lane);
  q = reduce(q, cache, lane);
  k = reduce(k, cache, lane);
  if (!lane) {
    Duplex s = range_duplex(duplex);
    put_field(s, c);
    put_field(s, q);
    put_field(s, k);
    F r = F(0);
    if (!draw_field(s, r))
      atomic_store_explicit(status, 1u, memory_order_relaxed);
    save_range_duplex(s, duplex);
    proof[3 * p.x] = c;
    proof[3 * p.x + 1] = q;
    proof[3 * p.x + 2] = k;
    challenges[p.x] = r;
  }
}

kernel void cubic_fold_parallel(device F *terms [[buffer(0)]],
                                 device const F *points [[buffer(1)]],
                                 constant uint4 &p [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
  if (i >= p.y)
    return;
  uint low = p.w * ((2 * i) << p.x), high = low + p.w * (1u << p.x);
  for (uint j = 0; j < p.w; ++j)
    terms[low + j] = lerp(terms[low + j], terms[high + j], points[p.x]);
}

kernel void head_norm_inverses(device const uint *divisors [[buffer(0)]],
                                device F *out [[buffer(1)]],
                                constant uint &count [[buffer(4)]],
                                uint i [[thread_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
  uint divisor = i < count ? divisors[i] : 0;
  F x = F(divisor ? divisor : 1, 0, 0, 0);
  threadgroup F prefix[128], suffix[128], inverse;
  prefix[lane] = x;
  suffix[lane] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 1; step < 128; step *= 2) {
    F lo = lane >= step ? mul(prefix[lane - step], prefix[lane]) : prefix[lane];
    F hi = lane + step < 128 ? mul(suffix[lane], suffix[lane + step]) : suffix[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix[lane] = lo;
    suffix[lane] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!lane)
    inverse = field_inverse(prefix[127]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i < count) {
    F lower = lane ? prefix[lane - 1] : ONE;
    F upper = lane < 127 ? suffix[lane + 1] : ONE;
    out[i] = divisor ? mul(mul(lower, upper), inverse) : F(0);
  }
}

kernel void qkv_claims(device const F *parts [[buffer(0)]],
                        device F *claims [[buffer(1)]],
                        constant uint &count [[buffer(4)]],
                        uint projection [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
  F y = F(0), raw = F(0);
  uint offset = projection * count;
  for (uint i = lane; i < count; i += 128) {
    y = add(y, parts[2 * (offset + i)]);
    raw = add(raw, parts[2 * (offset + i) + 1]);
  }
  threadgroup F cache[4];
  y = reduce(y, cache, lane);
  raw = reduce(raw, cache, lane);
  if (!lane) {
    claims[2 * projection] = y;
    claims[2 * projection + 1] = sub(raw, scale_small(y, 16384));
  }
}

kernel void qkv_operands(device const int *hidden [[buffer(0)]],
                          device const F *tokens [[buffer(1)]],
                          device const F *matrices [[buffer(2)]],
                          device const F *beta [[buffer(3)]],
                          constant uint2 &p [[buffer(4)]],
                          device F *input [[buffer(5)]],
                          device F *weights [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= p.y * 1024)
    return;
  uint token = i / 1024, channel = i % 1024;
  F factor = F(0);
  for (uint j = 0; j < 3; ++j)
    factor = add(factor, mul(mul(beta[j], tokens[j * p.y + token]), matrices[j * 1024 + channel]));
  input[i] = token < p.x ? integer(hidden[i]) : F(0);
  weights[i] = factor;
}

// Coordinates are u64-aligned in the transcript preamble.
kernel void model_equality(device const ulong *point [[buffer(0)]],
                           device F *table [[buffer(1)]], constant uint2 &p [[buffer(4)]],
                           uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  if (p.y == 0xffffffffu) {
    if (i < p.x) table[i] = F(0);
    return;
  }
  threadgroup F upper;
  if (!lane) {
    F w = ONE;
    for (uint b = 7; b < p.y; ++b) {
      F r = pair_words(point[2*b], point[2*b+1]);
      w = mul(w, (i >> b) & 1u ? r : sub(ONE,r));
    }
    upper = w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i >= p.x) return;
  F w = upper;
  for (uint b = 0; b < min(7u,p.y); ++b) {
    F r = pair_words(point[2*b], point[2*b+1]);
    w = mul(w, (i >> b) & 1u ? r : sub(ONE,r));
  }
  table[i] = w;
}
