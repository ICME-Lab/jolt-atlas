#include <metal_stdlib>
using namespace metal;
// Independently implemented arithmetic over Akita's original prime.
struct Scalar {
  uint4 limb;
  static Scalar zero() { return Scalar{uint4(0)}; }
  static Scalar one() { return Scalar{uint4(1, 0, 0, 0)}; }
  static Scalar from_u64(ulong v) { return Scalar{uint4(uint(v), uint(v >> 32), 0, 0)}; }
  friend Scalar operator+(Scalar a, Scalar b) {
    uint4 v;
    ulong carry = 0;
    for (uint k = 0; k < 4; ++k) {
      carry += ulong(a.limb[k]) + b.limb[k];
      v[k] = uint(carry);
      carry >>= 32;
    }
    if (carry) {
      carry = 0xffffa7f7ul;
      for (uint k = 0; k < 4; ++k) {
        carry += v[k];
        v[k] = uint(carry);
        carry >>= 32;
      }
    }
    if (v.w == 0xffffffffu && v.z == 0xffffffffu && v.y == 0xffffffffu && v.x >= 0x5809u) {
      v.x -= 0x5809u;
      v.y = 0;
      v.z = 0;
      v.w = 0;
    }
    return Scalar{v};
  }
  friend Scalar operator-(Scalar a, Scalar b) {
    uint4 v;
    ulong borrow = 0;
    for (uint k = 0; k < 4; ++k) {
      ulong d = ulong(a.limb[k]) - b.limb[k] - borrow;
      v[k] = uint(d);
      borrow = d >> 63;
    }
    if (borrow) {
      borrow = 0xffffa7f7ul;
      for (uint k = 0; k < 4; ++k) {
        ulong d = ulong(v[k]) - borrow;
        v[k] = uint(d);
        borrow = d >> 63;
      }
    }
    return Scalar{v};
  }
  friend Scalar operator-(Scalar a) { return zero() - a; }
  static Scalar from_i64(long v) { return v < 0 ? -from_u64(0ul - ulong(v)) : from_u64(ulong(v)); }
  friend Scalar operator*(Scalar a, Scalar b) {
    uint words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = 0; i < 4; ++i) {
      ulong carry = 0;
      for (uint j = 0; j < 4; ++j) {
        ulong t = ulong(a.limb[i]) * b.limb[j] + words[i + j] + carry;
        words[i + j] = uint(t);
        carry = t >> 32;
      }
      words[i + 4] = uint(carry);
    }
    Scalar z = zero();
    for (int i = 7; i >= 0; --i) {
      ulong correction = ulong(z.limb.w) * 0xffffa7f7ul;
      z = Scalar{uint4(0, z.limb.x, z.limb.y, z.limb.z)} + from_u64(correction);
      z = z + from_u64(words[i]);
    }
    return z;
  }
};
inline Scalar mul_u64(Scalar a, ulong b) { return a * Scalar::from_u64(b); }
struct Config {
  uint v[24];
};
#define ARGS                                                                                       \
  device const uint *a [[buffer(0)]], device const uint *b [[buffer(1)]],                          \
      device const uint *c [[buffer(2)]], device uint *out [[buffer(3)]],                          \
      constant Config &cfg [[buffer(4)]], device atomic_uint *error [[buffer(5)]]
inline Scalar scalar(device const uint *p, uint i) {
  return Scalar{uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3])};
}
inline void store(device uint *p, uint i, Scalar x) {
  for (uint k = 0; k < 4; ++k)
    p[4 * i + k] = x.limb[k];
}
inline int byte_signed(device const uint *p, uint i) {
  return int(char((p[i / 4] >> (8 * (i % 4))) & 255));
}
inline uint byte_value(device const uint *p, uint i) { return (p[i / 4] >> (8 * (i % 4))) & 255; }
inline Scalar value(device const uint *p, uint offset, uint i, uint kind) {
  if (kind == 0)
    return scalar(p + offset, i);
  if (kind == 1)
    return Scalar::from_i64(int(p[offset + i]));
  if (kind == 3)
    return Scalar::from_i64(byte_signed(p + offset, i));
  if (kind == 5)
    return Scalar::from_i64(long(ulong(p[offset + 2 * i]) | (ulong(p[offset + 2 * i + 1]) << 32)));
  if (kind == 6)
    return Scalar::from_u64(ulong(p[offset + 2 * i]) | (ulong(p[offset + 2 * i + 1]) << 32));
  return Scalar::from_u64(byte_value(p + offset, i / 16) == i % 16);
}
inline void flag(device atomic_uint *p, uint v) {
  atomic_fetch_or_explicit(p, v, memory_order_relaxed);
}
// All callers use fresh output allocations. No shader launches host work.
kernel void projection(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  uint width = cfg.v[12], columns = cfg.v[13], shift = cfg.v[14];
  uint row = i / columns, col = i % columns;
  ulong lo = 0;
  long hi = 0;
  for (uint k = 0; k < width; ++k) {
    long product =
        long(int(a[cfg.v[0] + row * width + k])) * long(int(b[cfg.v[1] + col * width + k]));
    ulong prev = lo;
    lo += ulong(product);
    hi += long(product < 0 ? -1 : 0) + long(lo < prev);
  }
  ulong mask = (1ul << shift) - 1, rem = lo & mask;
  ulong quotient = shift ? (lo >> shift) | (ulong(hi) << (64 - shift)) : lo;
  long upper = shift ? hi >> shift : hi;
  long q = long(quotient), bias = int(c[cfg.v[2] + col]);
  bool ok =
      upper == (q < 0 ? -1l : 0l) && q >= long(-2147483648) - bias && q <= long(2147483647) - bias;
  if (!ok) {
    flag(error, 1);
    out[cfg.v[3] + i] = 0;
  } else
    out[cfg.v[3] + i] = uint(int(q + bias));
  out[cfg.v[3] + cfg.v[7] + i] = uint(rem);
}
kernel void lookup(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  long at = long(int(a[cfg.v[0] + i])) - long(int(cfg.v[12]));
  at = clamp(at, 0l, long(cfg.v[5]) - 1);
  out[cfg.v[3] + i] = b[cfg.v[1] + uint(at)];
}
kernel void combine(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  long v = long(int(a[cfg.v[0] + i])) + long(int(b[cfg.v[1] + i]));
  if (v < -2147483648l || v > 2147483647l)
    flag(error, 2);
  out[cfg.v[3] + i] = uint(v);
}
kernel void onehot(ARGS, uint word [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint chunks = (cfg.v[12] + 3) / 4, n = cfg.v[13];
  if (word >= (n + 3) / 4)
    return;
  uint packed = 0;
  for (uint k = 0; k < 4; ++k) {
    uint at = 4 * word + k;
    if (at >= n)
      break;
    uint index = at / chunks, bits = cfg.v[12];
    ulong raw;
    bool negative = false;
    if (cfg.v[8] == 1) {
      long x = int(a[cfg.v[0] + index]);
      raw = ulong(x);
      negative = x < 0;
    } else {
      raw = ulong(a[cfg.v[0] + 2 * index]) | (ulong(a[cfg.v[0] + 2 * index + 1]) << 32);
      negative = cfg.v[8] == 5 && long(raw) < 0;
    }
    bool valid;
    if (cfg.v[14]) {
      valid = bits == 64 || (long(raw) >= -(1l << (bits - 1)) && long(raw) < (1l << (bits - 1)));
      raw += 1ul << (bits - 1);
    } else
      valid = !negative && (bits == 64 || (raw >> bits) == 0);
    if (!valid)
      flag(error, 4);
    packed |= uint((raw >> (4 * (at % chunks))) & 15) << (8 * k);
  }
  out[cfg.v[3] + word] = packed;
}
kernel void linear(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i < cfg.v[7])
    store(out + cfg.v[3], i,
          value(a, cfg.v[0], i, cfg.v[8]) * scalar(c + cfg.v[2], 0) +
              value(b, cfg.v[1], i, cfg.v[9]) * scalar(c + cfg.v[2], 1));
}
kernel void fold(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  Scalar l = value(a, cfg.v[0], 2 * i, cfg.v[8]), h = value(a, cfg.v[0], 2 * i + 1, cfg.v[8]);
  store(out + cfg.v[3], i, l + scalar(b + cfg.v[1], 0) * (h - l));
}
kernel void round_coefficients(ARGS, uint i [[thread_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]],
                               uint group [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  Scalar q[3] = {Scalar::zero(), Scalar::zero(), Scalar::zero()};
  if (2 * i < cfg.v[4]) {
    Scalar x = value(a, cfg.v[0], 2 * i, cfg.v[8]),
           dx = value(a, cfg.v[0], 2 * i + 1, cfg.v[8]) - x,
           y = value(b, cfg.v[1], 2 * i, cfg.v[9]),
           dy = value(b, cfg.v[1], 2 * i + 1, cfg.v[9]) - y;
    q[0] = x * y;
    q[1] = x * dy + dx * y;
    q[2] = dx * dy;
  }
  threadgroup uint4 partials[12];
  for (uint j = 0; j < 3; ++j) {
    uint4 v = q[j].limb;
    for (uint d = 16; d; d >>= 1)
      v = (Scalar{v} + Scalar{simd_shuffle_down(v, d)}).limb;
    if ((lane & 31) == 0)
      partials[4 * j + lane / 32] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 3) {
    Scalar v = Scalar::zero();
    for (uint w = 0; w < 4; ++w)
      v = v + Scalar{partials[4 * lane + w]};
    store(out + cfg.v[3], 3 * group + lane, v);
  }
}
inline uint residue(device const uint *p, uint i, uint q) {
  ulong r = 0;
  for (int k = 3; k >= 0; --k)
    r = ((r << 32) + p[4 * i + uint(k)]) % q;
  return uint(r);
}
inline void transform(threadgroup uint *shared, device const uint *roots, uint n, uint q, uint t) {
  for (uint width = 1; width < n; width <<= 1) {
    uint j = t % width, at = (t / width) * 2 * width + j;
    uint x = shared[at], y = uint(ulong(shared[at + width]) * roots[j * n / (2 * width)] % q);
    shared[at] = x + y >= q ? x + y - q : x + y;
    shared[at + width] = x >= y ? x - y : x + q - y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void key_transform(ARGS, uint t [[thread_index_in_threadgroup]],
                          uint g [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint n = cfg.v[12], rings = cfg.v[13] / n, prime = g / rings, ring = g % rings,
       stride = 8 + 4 * n;
  device const uint *roots = c + cfg.v[2] + prime * stride;
  uint q = roots[0];
  threadgroup uint v[1024];
  for (uint k = 0; k < 2; ++k) {
    uint at = 2 * t + k, rev = reverse_bits(at) >> (32 - ctz(n));
    uint x = residue(a + cfg.v[0], ring * n + rev, q);
    v[at] = cfg.v[14] ? x : uint(ulong(x) * roots[8 + rev] % q);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  transform(v, roots + 8 + n, n, q, t);
  for (uint k = 0; k < 2; ++k) {
    uint at = 2 * t + k;
    out[cfg.v[3] + (prime * rings + ring) * n + at] = v[at];
  }
}
kernel void ring_product(ARGS, uint t [[thread_index_in_threadgroup]],
                         uint g [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint n = cfg.v[12], rows = cfg.v[13], columns = cfg.v[14], batches = cfg.v[15], tile = cfg.v[16],
       tiles = cfg.v[17], rowtiles = (rows + 3) / 4;
  uint rt = g % rowtiles;
  g /= rowtiles;
  uint part = g % tiles;
  g /= tiles;
  uint batch = g % batches, prime = g / batches;
  device const uint *roots = c + cfg.v[2] + prime * (8 + 4 * n);
  uint q = roots[0];
  threadgroup uint v[1024];
  ulong sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint col = part * tile; col < min(columns, (part + 1) * tile); ++col) {
    for (uint k = 0; k < 2; ++k) {
      uint at = 2 * t + k, rev = reverse_bits(at) >> (32 - ctz(n)),
           index = (batch * columns + col) * n + rev;
      int x = cfg.v[8] == 3 ? byte_signed(a + cfg.v[0], index)
                            : int(byte_value(a + cfg.v[0], index / 16) == index % 16);
      uint z = x < 0 ? q - uint(-x) : uint(x);
      v[at] = cfg.v[18] ? z : uint(ulong(z) * roots[8 + rev] % q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    transform(v, roots + 8 + n, n, q, t);
    for (uint r = 0; r < 4; ++r)
      if (4 * rt + r < rows)
        for (uint k = 0; k < 2; ++k) {
          uint at = 2 * t + k, key = ((prime * rows + 4 * rt + r) * columns + col) * n + at;
          sums[2 * r + k] = (sums[2 * r + k] + ulong(v[at]) * b[cfg.v[1] + key]) % q;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0; r < 4; ++r)
    if (4 * rt + r < rows)
      for (uint k = 0; k < 2; ++k) {
        uint index =
            ((((prime * batches + batch) * rows + 4 * rt + r) * tiles + part) * n + 2 * t + k);
        out[cfg.v[3] + index] = uint(sums[2 * r + k]);
      }
}
// CRT reconstructs centered signed integer convolutions before field reduction.
inline Scalar reconstruct(thread const uint *residues, device const uint *params, uint stride) {
  uint x[6] = {0, 0, 0, 0, 0, 0}, product[6] = {1, 0, 0, 0, 0, 0};
  for (uint prime = 0; prime < 6; ++prime) {
    uint q = params[prime * stride];
    ulong xm = 0;
    for (int k = 5; k >= 0; --k)
      xm = ((xm << 32) + x[k]) % q;
    uint d = uint((ulong(residues[prime]) + q - xm) % q);
    d = uint(ulong(d) * params[prime * stride + 2] % q);
    ulong carry = 0;
    for (uint k = 0; k < 6; ++k) {
      carry += ulong(product[k]) * d + x[k];
      x[k] = uint(carry);
      carry >>= 32;
    }
    carry = 0;
    for (uint k = 0; k < 6; ++k) {
      carry += ulong(product[k]) * q;
      product[k] = uint(carry);
      carry >>= 32;
    }
  }
  bool negative = false;
  for (int k = 5; k >= 0; --k) {
    uint midpoint = (product[k] >> 1) | (k < 5 ? product[k + 1] << 31 : 0);
    if (x[k] != midpoint) {
      negative = x[k] > midpoint;
      break;
    }
  }
  if (negative) {
    ulong borrow = 0;
    for (uint k = 0; k < 6; ++k) {
      ulong d = ulong(product[k]) - x[k] - borrow;
      x[k] = uint(d);
      borrow = d >> 63;
    }
  }
  Scalar z = Scalar::zero();
  for (int k = 5; k >= 0; --k)
    z = mul_u64(z, 1ul << 32) + Scalar::from_u64(x[k]);
  return negative ? -z : z;
}
kernel void ring_finish(ARGS, uint t [[thread_index_in_threadgroup]],
                        uint ring [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint n = cfg.v[12], rows = cfg.v[13], batches = cfg.v[15], tiles = cfg.v[17], stride = 8 + 4 * n;
  threadgroup uint v[1024];
  uint remainders[12];
  for (uint prime = 0; prime < 6; ++prime) {
    device const uint *roots = c + cfg.v[2] + prime * stride;
    uint q = roots[0];
    for (uint k = 0; k < 2; ++k) {
      uint at = 2 * t + k, rev = reverse_bits(at) >> (32 - ctz(n));
      ulong sum = 0;
      for (uint part = 0; part < tiles; ++part)
        sum = (sum + a[cfg.v[0] + ((prime * batches * rows + ring) * tiles + part) * n + rev]) % q;
      v[at] = uint(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    transform(v, roots + 8 + 2 * n, n, q, t);
    for (uint k = 0; k < 2; ++k) {
      uint at = 2 * t + k;
      uint x = uint(ulong(v[at]) * roots[1] % q);
      remainders[2 * prime + k] = cfg.v[18] ? x : uint(ulong(x) * roots[8 + 3 * n + at] % q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint k = 0; k < 2; ++k) {
    uint r[6];
    for (uint j = 0; j < 6; ++j)
      r[j] = remainders[2 * j + k];
    store(out + cfg.v[3], ring * n + 2 * t + k, reconstruct(r, c + cfg.v[2], stride));
  }
}

// Native Keccak-f[1600], derived from its theta/rho/pi/chi/iota definition.
// Transcript absorbs overwrite rate words. This is not the SHA3 XOR absorb.
inline ulong rol(ulong x, uint r) { return r ? (x << r) | (x >> (64 - r)) : x; }
struct Sponge {
  ulong x[25];
  uint absorb, squeeze;
};
inline void permute(thread Sponge &s) {
  uchar lfsr = 1;
  for (uint round = 0; round < 24; ++round) {
    ulong parity[5], mixed[25];
    for (uint x = 0; x < 5; ++x) {
      parity[x] = 0;
      for (uint y = 0; y < 5; ++y)
        parity[x] ^= s.x[x + 5 * y];
    }
    for (uint x = 0; x < 5; ++x) {
      ulong d = parity[(x + 4) % 5] ^ rol(parity[(x + 1) % 5], 1);
      for (uint y = 0; y < 5; ++y)
        s.x[x + 5 * y] ^= d;
    }
    mixed[0] = s.x[0];
    uint x = 1, y = 0;
    for (uint k = 0; k < 24; ++k) {
      uint next = (2 * x + 3 * y) % 5;
      mixed[y + 5 * next] = rol(s.x[x + 5 * y], ((k + 1) * (k + 2) / 2) % 64);
      x = y;
      y = next;
    }
    for (uint row = 0; row < 5; ++row)
      for (uint col = 0; col < 5; ++col)
        s.x[col + 5 * row] = mixed[col + 5 * row] ^
                             ((~mixed[(col + 1) % 5 + 5 * row]) & mixed[(col + 2) % 5 + 5 * row]);
    ulong constant_value = 0;
    for (uint k = 0; k < 7; ++k) {
      if (lfsr & 1)
        constant_value ^= 1ul << ((1u << k) - 1);
      lfsr = uchar((uint(lfsr) << 1) ^ ((lfsr & 128) ? 0x71u : 0u));
    }
    s.x[0] ^= constant_value;
  }
}
inline void absorb_word(thread Sponge &s, ulong word) {
  if (s.absorb == 136) {
    permute(s);
    s.absorb = 0;
  }
  s.x[s.absorb / 8] = word;
  s.absorb += 8;
  s.squeeze = 136;
}
inline ulong squeeze_word(thread Sponge &s) {
  s.absorb = 0;
  if (s.squeeze == 136) {
    permute(s);
    s.squeeze = 0;
  }
  ulong word = s.x[s.squeeze / 8];
  s.squeeze += 8;
  return word;
}
inline Sponge load_sponge(device const uint *p) {
  Sponge s;
  for (uint i = 0; i < 25; ++i)
    s.x[i] = ulong(p[2 * i]) | (ulong(p[2 * i + 1]) << 32);
  s.absorb = p[50];
  s.squeeze = p[51];
  return s;
}
inline void save_sponge(device uint *p, thread const Sponge &s) {
  for (uint i = 0; i < 25; ++i) {
    p[2 * i] = uint(s.x[i]);
    p[2 * i + 1] = uint(s.x[i] >> 32);
  }
  p[50] = s.absorb;
  p[51] = s.squeeze;
}
inline void absorb_scalar(thread Sponge &s, Scalar x) {
  absorb_word(s, ulong(x.limb.x) | (ulong(x.limb.y) << 32));
  absorb_word(s, ulong(x.limb.z) | (ulong(x.limb.w) << 32));
}
inline void put_byte(device uint *words, uint at, uint x) {
  uint shift = 8 * (at % 4);
  words[at / 4] = (words[at / 4] & ~(255u << shift)) | ((x & 255) << shift);
}
// Ballots select a valid candidate. The winning post-check state is retained.
inline bool pow_draw(device uint *state, device uint *wire, uint at, uint bits, uint t,
                     threadgroup uint *votes, device atomic_uint *error) {
  if (!bits) {
    if (t == 0)
      wire[at / 4 + 3] = 0;
    return true;
  }
  uint width = bits <= 5 ? 32 : 128;
  ulong base = 0, limit = bits == 57 ? ~0ul : (1ul << (bits + 7)) - 1;
  for (;;) {
    ulong nonce = base + t;
    bool active = t < width && nonce >= base && nonce <= limit, valid = false;
    uint vote = 0;
    Sponge local;
    if (t < width) {
      local = load_sponge(state);
      if (active) {
        absorb_word(local, nonce);
        valid = (squeeze_word(local) & ((1ul << bits) - 1)) == 0;
      }
      vote = uint(simd_vote::vote_t(simd_ballot(valid)));
    }
    if ((t & 31) == 0)
      votes[t / 32] = vote;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint selected = 128;
    for (uint group = 0; group < 4; ++group)
      if (votes[group]) {
        selected = 32 * group + ctz(votes[group]);
        break;
      }
    if (selected < 128) {
      if (t == selected) {
        save_sponge(state, local);
        uint len = 0;
        do {
          uint part = uint(nonce & 127);
          nonce >>= 7;
          put_byte(wire, at + len++, part | (nonce ? 128u : 0u));
        } while (nonce);
        wire[at / 4 + 3] = len;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      return true;
    }
    if (limit - base < width) {
      if (t == 0)
        flag(error, 8);
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      return false;
    }
    base += width;
  }
}
inline void draw_scalars(thread Sponge &s, device uint *destination, uint count, uint candidates,
                         device atomic_uint *error) {
  uint accepted = 0;
  for (uint i = 0; i < candidates; ++i) {
    ulong low = squeeze_word(s), high = squeeze_word(s);
    bool canonical = high != ~0ul || low < 0xffffffff00005809ul;
    if (canonical && accepted < count) {
      store(destination, accepted++,
            Scalar{uint4(uint(low), uint(low >> 32), uint(high), uint(high >> 32))});
    }
  }
  if (accepted != count)
    flag(error, 16);
}
#define CHANNEL_ARGS                                                                               \
  device uint *state [[buffer(0)]], device const uint *input [[buffer(1)]],                        \
      device uint *result [[buffer(2)]], device uint *wire [[buffer(3)]],                          \
      constant Config &cfg [[buffer(4)]], device atomic_uint *error [[buffer(5)]]
kernel void channel(CHANNEL_ARGS, uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint mode = cfg.v[12];
  if (mode < 2) {
    if (t)
      return;
    Sponge s;
    if (mode == 0) {
      for (uint k = 0; k < 25; ++k)
        s.x[k] = 0;
      s.absorb = 0;
      s.squeeze = 136;
    } else
      s = load_sponge(state + cfg.v[0]);
    for (uint i = 0; i < cfg.v[13] / 8; ++i)
      absorb_word(s, ulong(input[cfg.v[1] + 2 * i]) | (ulong(input[cfg.v[1] + 2 * i + 1]) << 32));
    save_sponge(state + cfg.v[0], s);
    return;
  }
  threadgroup uint votes[4];
  if (!pow_draw(state + cfg.v[0], wire + cfg.v[3], 0, cfg.v[14], t, votes, error))
    return;
  if (t == 0) {
    Sponge s = load_sponge(state + cfg.v[0]);
    draw_scalars(s, result + cfg.v[2], cfg.v[15], cfg.v[16], error);
    save_sponge(state + cfg.v[0], s);
  }
}
kernel void sumcheck_start(CHANNEL_ARGS, uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (t || atomic_load_explicit(error, memory_order_relaxed))
    return;
  Scalar claim = scalar(input + cfg.v[1], 0);
  store(result + cfg.v[2], 0, claim);
  if (cfg.v[12] == 2) {
    uint n = cfg.v[13];
    store(result + cfg.v[2], n + 1, scalar(input + cfg.v[1], 1));
    store(result + cfg.v[2], n + 2, scalar(input + cfg.v[1], 2));
    for (uint j = 0; j < n; ++j)
      store(result + cfg.v[2], n + 3 + j, scalar(input + cfg.v[1], 3 + j));
    store(result + cfg.v[2], 2 * n + 3, Scalar::one());
  }
  Sponge s = load_sponge(state + cfg.v[0]);
  absorb_scalar(s, claim);
  save_sponge(state + cfg.v[0], s);
}
kernel void sumcheck_round(CHANNEL_ARGS, uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint round = cfg.v[12];
  Scalar sums[2] = {Scalar::zero(), Scalar::zero()};
  for (uint row = t; row < cfg.v[5] / 3; row += 128) {
    sums[0] = sums[0] + scalar(input + cfg.v[1], 3 * row);
    sums[1] = sums[1] + scalar(input + cfg.v[1], 3 * row + 2);
  }
  threadgroup uint4 reduced[8];
  threadgroup uint votes[4];
  for (uint k = 0; k < 2; ++k) {
    for (uint step = 16; step; step >>= 1)
      sums[k] = sums[k] + Scalar{simd_shuffle_down(sums[k].limb, step)};
    if ((t & 31) == 0)
      reduced[4 * k + t / 32] = sums[k].limb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    Scalar q0 = Scalar::zero(), q2 = Scalar::zero();
    for (uint k = 0; k < 4; ++k) {
      q0 = q0 + Scalar{reduced[k]};
      q2 = q2 + Scalar{reduced[4 + k]};
    }
    store(wire + cfg.v[3], 0, q0);
    store(wire + cfg.v[3], 1, q2);
    Sponge s = load_sponge(state + cfg.v[0]);
    absorb_scalar(s, q0);
    absorb_scalar(s, q2);
    save_sponge(state + cfg.v[0], s);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (!pow_draw(state + cfg.v[0], wire + cfg.v[3], 32, cfg.v[13], t, votes, error))
    return;
  if (t == 0) {
    Sponge s = load_sponge(state + cfg.v[0]);
    draw_scalars(s, result + cfg.v[2] + 4 * (round + 1), 1, 2, error);
    Scalar r = scalar(result + cfg.v[2], round + 1), q0 = scalar(wire + cfg.v[3], 0),
           q2 = scalar(wire + cfg.v[3], 1), q1 = scalar(result + cfg.v[2], 0) - q0 - q0 - q2;
    store(result + cfg.v[2], 0, q0 + r * (q1 + r * q2));
    save_sponge(state + cfg.v[0], s);
  }
}
kernel void sumcheck_end(ARGS, uint t [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (t)
    return;
  Scalar x = value(a, cfg.v[0], 0, cfg.v[8]), y = value(b, cfg.v[1], 0, cfg.v[9]);
  if (any((x * y).limb != scalar(c + cfg.v[2], 0).limb))
    flag(error, 32);
}

// SHAKE256 uses XOR absorption and FIPS 202 padding. It shares only Keccak-f
// with the overwrite-mode Fiat-Shamir sponge, not its absorption convention.
inline void shake_byte(thread Sponge &s, uint byte) {
  s.x[s.absorb / 8] ^= ulong(byte & 255) << (8 * (s.absorb % 8));
  if (++s.absorb == 136) {
    permute(s);
    s.absorb = 0;
  }
}
inline void shake_finish(thread Sponge &s) {
  s.x[s.absorb / 8] ^= 0x1ful << (8 * (s.absorb % 8));
  s.x[16] ^= 0x8000000000000000ul;
  permute(s);
  s.squeeze = 0;
  s.absorb = 0;
}
kernel void setup_pages(ARGS, uint page [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint first = page * 4096;
  if (first >= cfg.v[7])
    return;
  Sponge s;
  for (uint k = 0; k < 25; ++k)
    s.x[k] = 0;
  s.absorb = 0;
  s.squeeze = 136;
  for (uint i = 0; i < cfg.v[12]; ++i)
    shake_byte(s, byte_value(a + cfg.v[0], i));
  for (uint k = 0; k < 8; ++k)
    shake_byte(s, uint(ulong(page) >> (8 * k)));
  shake_finish(s);
  uint stop = min(cfg.v[7], first + 4096), at = first;
  while (at < stop) {
    ulong low = squeeze_word(s), high = squeeze_word(s);
    if (high != ~0ul || low < 0xffffffff00005809ul) {
      store(out + cfg.v[3], at++,
            Scalar{uint4(uint(low), uint(low >> 32), uint(high), uint(high >> 32))});
    }
  }
}
inline bool centered_negative(uint4 z) {
  // floor(p/2) = 0x7fffffffffffffffffffffff80002c04.
  uint4 midpoint = uint4(0x80002c04u, 0xffffffffu, 0xffffffffu, 0x7fffffffu);
  for (int k = 3; k >= 0; --k)
    if (z[k] != midpoint[k])
      return z[k] > midpoint[k];
  return false;
}
kernel void balanced_digits(ARGS, uint word [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (4 * word >= cfg.v[4])
    return;
  uint bits = cfg.v[12], depth = cfg.v[13], degree = cfg.v[14], ring = 4 * word / degree,
       at = 4 * word % degree;
  uint4 values[4];
  for (uint k = 0; k < 4; ++k) {
    values[k] = scalar(a + cfg.v[0], 4 * word + k).limb;
    if (centered_negative(values[k])) {
      ulong carry = 0xffffa7f7ul;
      for (uint j = 0; j < 4; ++j) {
        carry += values[k][j];
        values[k][j] = uint(carry);
        carry >>= 32;
      }
    }
  }
  for (uint digit = 0; digit < depth; ++digit) {
    uint packed = 0;
    for (uint k = 0; k < 4; ++k) {
      uint low = values[k].x & ((1u << bits) - 1);
      bool carry = low >= (1u << (bits - 1));
      int small = int(low) - (carry ? int(1u << bits) : 0);
      packed |= uint(uchar(small)) << (8 * k);
      uint4 previous = values[k];
      for (uint j = 0; j < 3; ++j)
        values[k][j] = (previous[j] >> bits) | (previous[j + 1] << (32 - bits));
      values[k].w = uint(int(previous.w) >> bits);
      if (carry) {
        ulong add = 1;
        for (uint j = 0; j < 4; ++j) {
          add += values[k][j];
          values[k][j] = uint(add);
          add >>= 32;
        }
      }
    }
    out[cfg.v[3] + ((ring * depth + digit) * degree + at) / 4] = packed;
  }
  for (uint k = 0; k < 4; ++k)
    if (any(values[k] != uint4(0)))
      flag(error, 64);
}

struct SignedWide {
  ulong lo;
  long hi;
};
inline SignedWide signed_product(long x, long y) {
  ulong a = x < 0 ? 0ul - ulong(x) : ulong(x), b = y < 0 ? 0ul - ulong(y) : ulong(y);
  uint v[4] = {0, 0, 0, 0};
  for (uint i = 0; i < 2; ++i) {
    ulong carry = 0;
    for (uint j = 0; j < 2; ++j) {
      ulong t = ulong(uint(a >> (32 * i))) * uint(b >> (32 * j)) + v[i + j] + carry;
      v[i + j] = uint(t);
      carry = t >> 32;
    }
    v[i + 2] = uint(carry);
  }
  SignedWide result{ulong(v[0]) | (ulong(v[1]) << 32), long(ulong(v[2]) | (ulong(v[3]) << 32))};
  if ((x < 0) != (y < 0)) {
    result.lo = 0ul - result.lo;
    result.hi = long(~ulong(result.hi) + ulong(result.lo == 0));
  }
  return result;
}
inline void accumulate(thread SignedWide &a, SignedWide b) {
  ulong previous = a.lo;
  a.lo += b.lo;
  a.hi = long(ulong(a.hi) + ulong(b.hi) + ulong(a.lo < previous));
}
inline bool rescale(SignedWide raw, uint bits, long bias, thread int &output,
                    thread ulong &remainder) {
  remainder = bits ? raw.lo & ((1ul << bits) - 1) : 0;
  ulong low = bits ? (raw.lo >> bits) | (ulong(raw.hi) << (64 - bits)) : raw.lo;
  long high = bits ? raw.hi >> bits : raw.hi, q = long(low);
  bool valid =
      high == (q < 0 ? -1l : 0l) && q >= long(-2147483648) - bias && q <= long(2147483647) - bias;
  output = valid ? int(q + bias) : 0;
  return valid;
}
inline ulong2 unsigned_square(ulong x) {
  SignedWide r = signed_product(long(x), long(x));
  return ulong2(r.lo, ulong(r.hi));
}
inline bool no_greater(ulong2 a, ulong2 b) { return a.y < b.y || (a.y == b.y && a.x <= b.x); }
inline ulong integer_root(ulong2 x) {
  ulong r = 0;
  for (int bit = 32; bit >= 0; --bit) {
    ulong test = r | (1ul << bit);
    if (no_greater(unsigned_square(test), x))
      r = test;
  }
  return r;
}
inline long floor_quotient(long x, long positive) {
  long q = x / positive;
  if (x % positive < 0)
    --q;
  return q;
}
inline ulong raw_u64(device const uint *p, uint at) {
  return ulong(p[at]) | (ulong(p[at + 1]) << 32);
}
inline void store_u64(device uint *p, uint at, ulong value) {
  p[at] = uint(value);
  p[at + 1] = uint(value >> 32);
}
kernel void norm_statistics(ARGS, uint row [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint width = cfg.v[12];
  if (row >= cfg.v[4] / width)
    return;
  long sum = 0;
  if (cfg.v[13])
    for (uint i = 0; i < width; ++i)
      sum += int(a[cfg.v[0] + row * width + i]);
  long mean = floor_quotient(sum, width);
  ulong mean_rem = ulong(sum - mean * width), lo = 0, hi = 0;
  for (uint i = 0; i < width; ++i) {
    long d = long(int(a[cfg.v[0] + row * width + i])) - mean;
    ulong magnitude = d < 0 ? 0ul - ulong(d) : ulong(d), square = magnitude * magnitude,
          previous = lo;
    lo += square;
    hi += ulong(lo < previous);
  }
  uint v[4] = {uint(lo), uint(lo >> 32), uint(hi), uint(hi >> 32)};
  ulong remainder = 0;
  for (int i = 3; i >= 0; --i) {
    ulong current = (remainder << 32) | v[i];
    v[i] = uint(current / width);
    remainder = current % width;
  }
  ulong2 variance = ulong2(ulong(v[0]) | (ulong(v[1]) << 32), ulong(v[2]) | (ulong(v[3]) << 32));
  ulong previous = variance.x;
  variance.x += ulong(cfg.v[14]) | (ulong(cfg.v[15]) << 32);
  variance.y += ulong(variance.x < previous);
  ulong root = integer_root(variance);
  if (root == 0) {
    flag(error, 128);
    return;
  }
  device uint *stats = out + cfg.v[3] + 16 * row;
  store_u64(stats, 0, variance.x);
  store_u64(stats, 2, variance.y);
  store_u64(stats, 4, root);
  store_u64(stats, 6, ulong(mean));
  store_u64(stats, 8, remainder);
  store_u64(stats, 10, mean_rem);
  ulong2 square = unsigned_square(root);
  ulong gap = variance.x - square.x;
  store_u64(stats, 12, gap);
  stats[14] = width;
  stats[15] = 0;
}
kernel void normalize(ARGS, device const uint *stats_data [[buffer(6)]],
                      uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  uint width = cfg.v[12], bits = cfg.v[13], n = cfg.v[7];
  device const uint *stats = stats_data + cfg.v[14] + 16 * (i / width);
  ulong root = raw_u64(stats, 4);
  if (root == 0)
    return;
  long mean = long(raw_u64(stats, 6)), difference = long(int(a[cfg.v[0] + i])) - mean,
       scaled = difference * (1l << bits), q = floor_quotient(scaled, long(root));
  SignedWide product = signed_product(q, int(b[cfg.v[1] + i % width]));
  int y;
  ulong remainder;
  if (!rescale(product, bits, int(c[cfg.v[2] + i % width]), y, remainder))
    flag(error, 128);
  out[cfg.v[3] + i] = uint(y);
  store_u64(out + cfg.v[3] + n, 2 * i, ulong(q));
  store_u64(out + cfg.v[3] + 3 * n, 2 * i, ulong(scaled - q * long(root)));
  out[cfg.v[3] + 5 * n + i] = uint(remainder);
}
kernel void activate(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  if (i >= cfg.v[7])
    return;
  uint n = cfg.v[7], bits = cfg.v[13];
  int x = int(b[cfg.v[1] + i]);
  long index = clamp(long(x) - long(int(cfg.v[12])), 0l, long(cfg.v[6]) - 1),
       activated = max(long(x), 0l) + long(int(c[cfg.v[2] + uint(index)]));
  if (activated < -2147483648l || activated > 2147483647l) {
    flag(error, 256);
    return;
  }
  int y = int(activated);
  ulong remainder = 0;
  if (cfg.v[14] && !rescale(signed_product(int(a[cfg.v[0] + i]), activated), bits, 0, y, remainder))
    flag(error, 256);
  out[cfg.v[3] + i] = uint(y);
  out[cfg.v[3] + n + i] = uint(int(activated));
  out[cfg.v[3] + 2 * n + i] = uint(remainder);
}

kernel void rotary(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint heads = cfg.v[12], width = cfg.v[13], half_width = width / 2, channel = i % width,
       row = i / (width * heads), at = row * half_width + channel % half_width;
  SignedWide raw = signed_product(int(a[cfg.v[0] + i]), int(b[cfg.v[1] + at]));
  long sign = channel < half_width ? -1 : 1;
  accumulate(raw, signed_product(int(a[cfg.v[0] + (i / width) * width + (channel ^ half_width)]),
                                 sign * long(int(c[cfg.v[2] + at]))));
  int y;
  ulong remainder;
  if (!rescale(raw, cfg.v[14], 0, y, remainder))
    flag(error, 512);
  out[cfg.v[3] + i] = uint(y);
  out[cfg.v[3] + cfg.v[7] + i] = uint(remainder);
}
kernel void attention_scores(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint tokens = cfg.v[12], first = cfg.v[13], heads = cfg.v[15], kv = cfg.v[16], width = cfg.v[17],
       column = i % tokens, head = (i / tokens) % heads, row = first + i / (tokens * heads),
       group = head / (heads / kv);
  int y = 0;
  ulong remainder = 0;
  if (!cfg.v[20] || column <= row) {
    SignedWide raw{0, 0};
    for (uint k = 0; k < width; ++k) {
      long product = long(int(a[cfg.v[0] + (row * heads + head) * width + k])) *
                     int(b[cfg.v[1] + (column * kv + group) * width + k]);
      accumulate(raw, signed_product(product, int(cfg.v[18])));
    }
    if (!rescale(raw, 2 * cfg.v[19], 0, y, remainder))
      flag(error, 512);
  }
  out[cfg.v[3] + i] = uint(y);
  if (cfg.v[19] <= 15)
    out[cfg.v[3] + cfg.v[7] + i] = uint(remainder);
  else
    store_u64(out + cfg.v[3] + cfg.v[7], 2 * i, remainder);
}
inline ulong reduce_unsigned(ulong value, threadgroup ulong *partials, uint t) {
  for (uint distance = 16; distance; distance >>= 1) {
    uint2 limbs = simd_shuffle_down(uint2(uint(value), uint(value >> 32)), distance);
    value += ulong(limbs.x) | (ulong(limbs.y) << 32);
  }
  if ((t & 31) == 0)
    partials[t / 32] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong sum = 0;
  for (uint w = 0; w < 4; ++w)
    sum += partials[w];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}
kernel void softmax_rows(ARGS, uint t [[thread_index_in_threadgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
  threadgroup uint halt;
  if (t == 0)
    halt = atomic_load_explicit(error, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (halt)
    return;
  uint tokens = cfg.v[12], heads = cfg.v[15], global_row = cfg.v[13] + row / heads,
       count = cfg.v[20] ? global_row + 1 : tokens, last = cfg.v[5] - 1;
  threadgroup int maxima[4];
  threadgroup long low, high, middle;
  threadgroup ulong partials[4];
  int maximum = -2147483647 - 1;
  for (uint k = t; k < count; k += 128)
    maximum = max(maximum, int(a[cfg.v[0] + row * tokens + k]));
  maximum = simd_max(maximum);
  if ((t & 31) == 0)
    maxima[t / 32] = maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    int max_value = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    low = max_value;
    high = long(max_value) + last;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  while (low < high) {
    if (t == 0)
      middle = low + (high - low) / 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong subtotal = 0;
    for (uint k = t; k < count; k += 128) {
      uint at = uint(min(middle - long(int(a[cfg.v[0] + row * tokens + k])), long(last)));
      subtotal += b[cfg.v[1] + at];
    }
    ulong sum = reduce_unsigned(subtotal, partials, t);
    if (t == 0) {
      if (sum <= cfg.v[18])
        high = middle;
      else
        low = middle + 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ulong subtotal = 0, previous = 0;
  for (uint k = t; k < count; k += 128) {
    long at = min(low - long(int(a[cfg.v[0] + row * tokens + k])), long(last));
    subtotal += b[cfg.v[1] + uint(at)];
    previous += at == 0 ? ulong(cfg.v[18]) + 1 : b[cfg.v[1] + uint(at - 1)];
  }
  ulong sum = reduce_unsigned(subtotal, partials, t),
        before = reduce_unsigned(previous, partials, t);
  if (t == 0) {
    uint rows = cfg.v[14] * heads;
    if (sum > cfg.v[18] || before <= cfg.v[18])
      flag(error, 512);
    store_u64(out + cfg.v[3], 2 * row, ulong(low));
    store_u64(out + cfg.v[3] + 2 * rows, 2 * row, ulong(cfg.v[18]) - sum);
    store_u64(out + cfg.v[3] + 4 * rows, 2 * row, before - ulong(cfg.v[18]) - 1);
  }
}
kernel void softmax_values(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint tokens = cfg.v[12], row = i / tokens, col = i % tokens,
       global_row = cfg.v[13] + row / cfg.v[15], last = cfg.v[5] - 1;
  uint probability = 0, index = 0;
  ulong excess = 0;
  if (!cfg.v[20] || col <= global_row) {
    long raw = long(raw_u64(c + cfg.v[2], 2 * row)) - long(int(a[cfg.v[0] + i]));
    index = uint(min(raw, long(last)));
    excess = ulong(raw - index);
    probability = b[cfg.v[1] + index];
  }
  out[cfg.v[3] + i] = probability;
  out[cfg.v[3] + cfg.v[7] + i] = index;
  store_u64(out + cfg.v[3] + 2 * cfg.v[7], 2 * i, excess);
}
kernel void attention_values(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint tokens = cfg.v[12], heads = cfg.v[15], kv = cfg.v[16], width = cfg.v[17],
       channel = i % width, head = (i / width) % heads, row = i / (width * heads),
       group = head / (heads / kv);
  SignedWide raw{0, 0};
  uint count = cfg.v[20] ? cfg.v[13] + row + 1 : tokens;
  for (uint k = 0; k < count; ++k)
    accumulate(raw, signed_product(int(a[cfg.v[0] + (row * heads + head) * tokens + k]),
                                   int(b[cfg.v[1] + (k * kv + group) * width + channel])));
  int y;
  ulong remainder;
  if (!rescale(raw, cfg.v[19], 0, y, remainder))
    flag(error, 512);
  out[cfg.v[3] + i] = uint(y);
  out[cfg.v[3] + cfg.v[7] + i] = uint(remainder);
}
kernel void scatter(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  out[cfg.v[3] + i] = a[cfg.v[0] + i];
}

kernel void embedding(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint width = cfg.v[12];
  int token = int(a[cfg.v[0] + i / width]);
  if (token < 0 || uint(token) >= cfg.v[13]) {
    flag(error, 1024);
    return;
  }
  out[cfg.v[3] + i] = b[cfg.v[1] + uint(token) * width + i % width];
}

// The last eight rounds fit in one threadgroup. Challenges, folding and
// messages stay on device; the wire format is unchanged from separate rounds.
kernel void sumcheck_tail(ARGS, device uint *state [[buffer(6)]],
                          uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  threadgroup uint4 left[256], right[256], sums[8];
  threadgroup uint votes[4];
  uint n = cfg.v[4];
  for (uint i = t; i < n; i += 128) {
    left[i] = value(a, cfg.v[0], i, cfg.v[8]).limb;
    right[i] = value(b, cfg.v[1], i, cfg.v[9]).limb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint round = cfg.v[12]; n > 1; ++round, n >>= 1) {
    Scalar x = Scalar::zero(), dx = Scalar::zero(), y = Scalar::zero(), dy = Scalar::zero();
    if (t < n / 2) {
      x = Scalar{left[2 * t]};
      dx = Scalar{left[2 * t + 1]} - x;
      y = Scalar{right[2 * t]};
      dy = Scalar{right[2 * t + 1]} - y;
    }
    Scalar q0 = x * y, q2 = dx * dy;
    for (uint step = 16; step; step >>= 1) {
      q0 = q0 + Scalar{simd_shuffle_down(q0.limb, step)};
      q2 = q2 + Scalar{simd_shuffle_down(q2.limb, step)};
    }
    if ((t & 31) == 0) {
      sums[t / 32] = q0.limb;
      sums[4 + t / 32] = q2.limb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *message = out + cfg.v[3] + 12 * (round - cfg.v[12]);
    if (t == 0) {
      q0 = Scalar::zero();
      q2 = Scalar::zero();
      for (uint j = 0; j < 4; ++j) {
        q0 = q0 + Scalar{sums[j]};
        q2 = q2 + Scalar{sums[4 + j]};
      }
      store(message, 0, q0);
      store(message, 1, q2);
      Sponge sponge = load_sponge(state + cfg.v[14]);
      absorb_scalar(sponge, q0);
      absorb_scalar(sponge, q2);
      save_sponge(state + cfg.v[14], sponge);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!pow_draw(state + cfg.v[14], message, 32, cfg.v[13], t, votes, error))
      return;
    if (t == 0) {
      Sponge sponge = load_sponge(state + cfg.v[14]);
      draw_scalars(sponge, const_cast<device uint *>(c) + cfg.v[2] + 4 * (round + 1), 1, 2, error);
      Scalar r = scalar(c + cfg.v[2], round + 1);
      q0 = scalar(message, 0);
      q2 = scalar(message, 1);
      Scalar q1 = scalar(c + cfg.v[2], 0) - q0 - q0 - q2;
      store(const_cast<device uint *>(c) + cfg.v[2], 0, q0 + r * (q1 + r * q2));
      save_sponge(state + cfg.v[14], sponge);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    Scalar r = scalar(c + cfg.v[2], round + 1);
    if (t < n / 2) {
      left[t] = (x + r * dx).limb;
      right[t] = (y + r * dy).limb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    store(const_cast<device uint *>(c) + cfg.v[2], cfg.v[15] + 1, Scalar{left[0]});
    store(const_cast<device uint *>(c) + cfg.v[2], cfg.v[15] + 2, Scalar{right[0]});
  }
}

inline Scalar equality_weight(device const uint *table, uint index, uint low) {
  uint split = 1u << low;
  return scalar(table, index & (split - 1)) * scalar(table, split + (index >> low));
}
kernel void eq_split(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint low = cfg.v[13], size = 1u << low;
  uint first = cfg.v[12] + (i >= size ? low : 0), bits = i >= size ? cfg.v[14] - low : low;
  uint address = i >= size ? i - size : i;
  Scalar weight = Scalar::one();
  for (uint j = 0; j < bits; ++j) {
    Scalar r = scalar(a + cfg.v[0], first + j);
    weight = weight * ((address >> j) & 1 ? r : Scalar::one() - r);
  }
  store(out + cfg.v[3], i, weight);
}
kernel void field_map(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  Scalar x = value(a, cfg.v[0], i, cfg.v[8]);
  store(out + cfg.v[3], i, cfg.v[12] ? x * (x + Scalar::one()) : x);
}
kernel void eq_coefficients(ARGS, uint i [[thread_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint degree = cfg.v[12];
  Scalar q[5] = {Scalar::zero(), Scalar::zero(), Scalar::zero(), Scalar::zero(), Scalar::zero()};
  if (2 * i < cfg.v[4]) {
    Scalar x = value(a, cfg.v[0], 2 * i, cfg.v[8]),
           dx = value(a, cfg.v[0], 2 * i + 1, cfg.v[8]) - x;
    q[0] = scalar(b + cfg.v[1], degree);
    for (int j = int(degree) - 1; j >= 0; --j) {
      for (uint k = degree; k > 0; --k)
        q[k] = q[k] * x + q[k - 1] * dx;
      q[0] = q[0] * x + scalar(b + cfg.v[1], j);
    }
    Scalar weight = equality_weight(c + cfg.v[2], i, cfg.v[13]);
    for (uint k = 1; k <= degree; ++k)
      q[k] = q[k] * weight;
  }
  threadgroup uint4 reduced[4];
  for (uint k = 1; k <= degree; ++k) {
    Scalar total = q[k];
    for (uint step = 16; step; step >>= 1)
      total = total + Scalar{simd_shuffle_down(total.limb, step)};
    if ((t & 31) == 0)
      reduced[t / 32] = total.limb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      Scalar sum = Scalar::zero();
      for (uint j = 0; j < 4; ++j)
        sum = sum + Scalar{reduced[j]};
      store(out + cfg.v[3], group * degree + k - 1, sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void eq_round(CHANNEL_ARGS, device const uint *anchor [[buffer(6)]],
                     uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint degree = cfg.v[14], round = cfg.v[12];
  threadgroup uint4 reduced[4];
  threadgroup uint votes[4];
  for (uint k = 0; k < degree; ++k) {
    Scalar sum = Scalar::zero();
    for (uint i = t; i < cfg.v[5] / degree; i += 128)
      sum = sum + scalar(input + cfg.v[1], i * degree + k);
    for (uint step = 16; step; step >>= 1)
      sum = sum + Scalar{simd_shuffle_down(sum.limb, step)};
    if ((t & 31) == 0)
      reduced[t / 32] = sum.limb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      sum = Scalar::zero();
      for (uint j = 0; j < 4; ++j)
        sum = sum + Scalar{reduced[j]};
      store(wire + cfg.v[3], k, sum);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    Sponge sponge = load_sponge(state + cfg.v[0]);
    for (uint k = 0; k < degree; ++k)
      absorb_scalar(sponge, scalar(wire + cfg.v[3], k));
    save_sponge(state + cfg.v[0], sponge);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (!pow_draw(state + cfg.v[0], wire + cfg.v[3], 16 * degree, cfg.v[13], t, votes, error))
    return;
  if (t == 0) {
    Sponge sponge = load_sponge(state + cfg.v[0]);
    draw_scalars(sponge, result + cfg.v[2] + 4 * (round + 1), 1, 2, error);
    Scalar r = scalar(result + cfg.v[2], round + 1), sum = Scalar::zero(),
           q = scalar(wire + cfg.v[3], degree - 1);
    for (uint k = 0; k < degree; ++k)
      sum = sum + scalar(wire + cfg.v[3], k);
    Scalar q0 = scalar(result + cfg.v[2], 0) - scalar(anchor + cfg.v[15], round) * sum;
    for (int k = int(degree) - 2; k >= 0; --k)
      q = q * r + scalar(wire + cfg.v[3], k);
    store(result + cfg.v[2], 0, q * r + q0);
    save_sponge(state + cfg.v[0], sponge);
  }
}
kernel void polynomial_end(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i)
    return;
  Scalar x = value(a, cfg.v[0], 0, cfg.v[8]), q = scalar(b + cfg.v[1], cfg.v[12]);
  for (int k = int(cfg.v[12]) - 1; k >= 0; --k)
    q = q * x + scalar(b + cfg.v[1], k);
  if (any(q.limb != scalar(c + cfg.v[2], 0).limb))
    flag(error, 32);
}
// Field times a signed integer, retaining the full product modulo p without
// expanding the integer into a four-limb generic multiplier.
inline Scalar integer_weight(Scalar weight, int v) {
  uint magnitude = v < 0 ? 0u - uint(v) : uint(v);
  uint4 low;
  ulong carry = 0;
  for (uint k = 0; k < 4; ++k) {
    ulong product = ulong(weight.limb[k]) * magnitude + carry;
    low[k] = uint(product);
    carry = product >> 32;
  }
  Scalar result = Scalar{low} + Scalar::from_u64(carry * 0xffffa7f7ul);
  return v < 0 ? -result : result;
}
kernel void contract_axis(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  uint rows = cfg.v[12], cols = cfg.v[13], padded = cfg.v[14], part = i / padded, col = i % padded;
  Scalar sum = Scalar::zero();
  if (col < cols)
    for (uint row = part * 128; row < min(rows, (part + 1) * 128); ++row) {
      Scalar weight = equality_weight(b + cfg.v[1], row, cfg.v[15]);
      if (cfg.v[8] == 1)
        sum = sum + integer_weight(weight, int(a[cfg.v[0] + row * cols + col]));
      else
        sum = sum + weight * value(a, cfg.v[0], row * cols + col, cfg.v[8]);
    }
  store(out + cfg.v[3], i, sum);
}
kernel void contract_finish(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  Scalar sum = Scalar::zero();
  for (uint j = 0; j < cfg.v[12]; ++j)
    sum = sum + scalar(a + cfg.v[0], j * cfg.v[13] + i);
  store(out + cfg.v[3], i, sum);
}
kernel void claim_join(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  if (cfg.v[12] == 0)
    store(out + cfg.v[3], i,
          i < cfg.v[4] ? scalar(a + cfg.v[0], i) : scalar(b + cfg.v[1], i - cfg.v[4]));
  else if (cfg.v[12] == 1)
    store(out + cfg.v[3], 0,
          (scalar(a + cfg.v[0], 0) - scalar(c + cfg.v[2], 0)) * Scalar::from_u64(1ul << cfg.v[13]) +
              scalar(b + cfg.v[1], 0));
  else
    store(out + cfg.v[3], 0,
          scalar(a + cfg.v[0], 0) * scalar(c + cfg.v[2], 0) + scalar(b + cfg.v[1], 0));
}
// Mass below a bound in the already-bound low coordinates. Each coordinate
// contributes p0=(1-tau)(1-r) or p1=tau*r; prefix products sum free low bits.
inline Scalar restricted_prefix(device const uint *control, uint n, uint k, long bound) {
  if (bound <= 0)
    return Scalar::zero();
  if (ulong(bound) >= (1ul << k))
    return scalar(control, 2 * n + 3 + k);
  Scalar sum = Scalar::zero(), high = Scalar::one();
  for (int j = int(k) - 1; j >= 0; --j) {
    Scalar p0 = scalar(control, 3 * n + 4 + j), p1 = scalar(control, 4 * n + 4 + j);
    if ((ulong(bound) >> j) & 1) {
      sum = sum + high * p0 * scalar(control, 2 * n + 3 + j);
      high = high * p1;
    } else
      high = high * p0;
  }
  return sum;
}
inline Scalar supported_weight(device const uint *control, uint n, uint k, ulong base, uint count,
                               uint lo0, uint hi0, uint lo1, uint hi1) {
  Scalar mass = Scalar::zero();
  if (count)
    mass = restricted_prefix(control, n, k, long(hi0) - long(base)) -
           restricted_prefix(control, n, k, long(lo0) - long(base));
  if (count > 1)
    mass = mass + restricted_prefix(control, n, k, long(hi1) - long(base)) -
           restricted_prefix(control, n, k, long(lo1) - long(base));
  return scalar(control, n + 1) * scalar(control, 2 * n + 3 + k) + scalar(control, n + 2) * mass;
}
kernel void relation_coefficients(ARGS, device const uint *ctl [[buffer(6)]],
                                  uint i [[thread_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]],
                                  uint group [[threadgroup_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint round = cfg.v[12], n = cfg.v[13];
  device const uint *control = ctl + cfg.v[15];
  Scalar q[3] = {Scalar::zero(), Scalar::zero(), Scalar::zero()};
  uint cells = round ? cfg.v[4] / 2 : cfg.v[4];
  if (2 * i < cells) {
    Scalar x, x1, y, y1;
    if (round == 0) {
      x = value(a, cfg.v[0], 2 * i, cfg.v[8]);
      x1 = value(a, cfg.v[0], 2 * i + 1, cfg.v[8]);
      y = value(b, cfg.v[1], 2 * i, cfg.v[9]);
      y1 = value(b, cfg.v[1], 2 * i + 1, cfg.v[9]);
    } else {
      Scalar r = scalar(control, round);
      uint first = 4 * i;
      Scalar w0 = value(a, cfg.v[0], first, cfg.v[8]);
      Scalar w1 = value(a, cfg.v[0], first + 2, cfg.v[8]);
      Scalar l0 = value(b, cfg.v[1], first, cfg.v[9]);
      Scalar l1 = value(b, cfg.v[1], first + 2, cfg.v[9]);
      x = w0 + r * (value(a, cfg.v[0], first + 1, cfg.v[8]) - w0);
      x1 = w1 + r * (value(a, cfg.v[0], first + 3, cfg.v[8]) - w1);
      y = l0 + r * (value(b, cfg.v[1], first + 1, cfg.v[9]) - l0);
      y1 = l1 + r * (value(b, cfg.v[1], first + 3, cfg.v[9]) - l1);
      uint offset = cfg.v[21] + 2 * i;
      store(out + cfg.v[3], offset, x);
      store(out + cfg.v[3], offset + 1, x1);
      store(out + cfg.v[3], offset + cells, y);
      store(out + cfg.v[3], offset + cells + 1, y1);
    }
    Scalar dx = x1 - x, dy = y1 - y;
    Scalar tau = scalar(control, n + 3 + round),
           suffix = equality_weight(c + cfg.v[2], i, cfg.v[14]);
    Scalar c0 = suffix * (Scalar::one() - tau) *
                supported_weight(control, n, round, ulong(2 * i) << round, cfg.v[16], cfg.v[17],
                                 cfg.v[18], cfg.v[19], cfg.v[20]);
    Scalar c1 = suffix * tau *
                supported_weight(control, n, round, ulong(2 * i + 1) << round, cfg.v[16], cfg.v[17],
                                 cfg.v[18], cfg.v[19], cfg.v[20]);
    Scalar dc = c1 - c0, g0 = x * (x + Scalar::one()), g1 = dx * (x + x + Scalar::one()),
           g2 = dx * dx;
    q[0] = x * y + c0 * g0;
    q[1] = dx * dy + c0 * g2 + dc * g1;
    q[2] = dc * g2;
  }
  threadgroup uint4 partial[4];
  for (uint j = 0; j < 3; ++j) {
    Scalar sum = q[j];
    for (uint step = 16; step; step >>= 1)
      sum = sum + Scalar{simd_shuffle_down(sum.limb, step)};
    if ((t & 31) == 0)
      partial[t / 32] = sum.limb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      sum = Scalar::zero();
      for (uint k = 0; k < 4; ++k)
        sum = sum + Scalar{partial[k]};
      store(out + cfg.v[3], 3 * group + j, sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void relation_round(CHANNEL_ARGS, uint t [[thread_index_in_threadgroup]]) {
  if (atomic_load_explicit(error, memory_order_relaxed))
    return;
  uint round = cfg.v[12], n = cfg.v[14];
  threadgroup uint4 partial[4];
  threadgroup uint votes[4];
  for (uint j = 0; j < 3; ++j) {
    Scalar sum = Scalar::zero();
    for (uint k = t; k < cfg.v[5] / 3; k += 128)
      sum = sum + scalar(input + cfg.v[1], 3 * k + j);
    for (uint step = 16; step; step >>= 1)
      sum = sum + Scalar{simd_shuffle_down(sum.limb, step)};
    if ((t & 31) == 0)
      partial[t / 32] = sum.limb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      sum = Scalar::zero();
      for (uint k = 0; k < 4; ++k)
        sum = sum + Scalar{partial[k]};
      store(wire + cfg.v[3], j, sum);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    Sponge sponge = load_sponge(state + cfg.v[0]);
    for (uint j = 0; j < 3; ++j)
      absorb_scalar(sponge, scalar(wire + cfg.v[3], j));
    save_sponge(state + cfg.v[0], sponge);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (!pow_draw(state + cfg.v[0], wire + cfg.v[3], 48, cfg.v[13], t, votes, error))
    return;
  if (t == 0) {
    Sponge sponge = load_sponge(state + cfg.v[0]);
    draw_scalars(sponge, result + cfg.v[2] + 4 * (round + 1), 1, 2, error);
    Scalar r = scalar(result + cfg.v[2], round + 1), q0 = scalar(wire + cfg.v[3], 0),
           q2 = scalar(wire + cfg.v[3], 1), q3 = scalar(wire + cfg.v[3], 2);
    Scalar q1 = scalar(result + cfg.v[2], 0) - q0 - q0 - q2 - q3;
    store(result + cfg.v[2], 0, q0 + r * (q1 + r * (q2 + r * q3)));
    Scalar tau = scalar(result + cfg.v[2], n + 3 + round),
           p0 = (Scalar::one() - tau) * (Scalar::one() - r), p1 = tau * r;
    store(result + cfg.v[2], 3 * n + 4 + round, p0);
    store(result + cfg.v[2], 4 * n + 4 + round, p1);
    store(result + cfg.v[2], 2 * n + 4 + round,
          scalar(result + cfg.v[2], 2 * n + 3 + round) * (p0 + p1));
    save_sponge(state + cfg.v[0], sponge);
  }
}
kernel void relation_end(ARGS, uint t [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || t)
    return;
  uint n = cfg.v[12];
  Scalar r = scalar(c + cfg.v[2], n);
  Scalar x = value(a, cfg.v[0], 0, cfg.v[8]), y = value(b, cfg.v[1], 0, cfg.v[9]);
  x = x + r * (value(a, cfg.v[0], 1, cfg.v[8]) - x);
  y = y + r * (value(b, cfg.v[1], 1, cfg.v[9]) - y);
  store(out + cfg.v[3], 0, x);
  store(out + cfg.v[3], 1, y);
  Scalar weight = supported_weight(c + cfg.v[2], n, n, 0, cfg.v[13], cfg.v[14], cfg.v[15],
                                   cfg.v[16], cfg.v[17]);
  if (any((x * y + weight * x * (x + Scalar::one())).limb != scalar(c + cfg.v[2], 0).limb))
    flag(error, 32);
}

kernel void negative_binary(ARGS, uint word [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || 4 * word >= cfg.v[7])
    return;
  uint packed = 0;
  for (uint j = 0; j < 4; ++j) {
    uint at = 4 * word + j, bit = at / cfg.v[4], coefficient = at % cfg.v[4];
    Scalar negative = -scalar(a + cfg.v[0], coefficient);
    packed |= (((negative.limb[bit / 32] >> (bit % 32)) & 1) ? 255u : 0u) << (8 * j);
  }
  out[cfg.v[3] + word] = packed;
}
kernel void root_addresses(ARGS, uint word [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || 64 * word >= cfg.v[7])
    return;
  uint packed = 0;
  for (uint j = 0; j < 4; ++j) {
    uint at = 4 * word + j, poly = at / cfg.v[13], row = at % cfg.v[13];
    uint digit = row < cfg.v[12] ? byte_value(a + cfg.v[0], poly * cfg.v[12] + row) : 16;
    packed |= digit << (8 * j);
  }
  out[cfg.v[3] + word] = packed;
}
kernel void outer_slices(ARGS, uint word [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || 4 * word >= cfg.v[7])
    return;
  uint packed = 0, polys = cfg.v[12], blocks = cfg.v[13], slices = cfg.v[14], width = cfg.v[15],
       block = cfg.v[16], segment = width / polys;
  for (uint j = 0; j < 4; ++j) {
    uint at = 4 * word + j, slice = at / width, local = at % width, poly = local / segment,
         cell = local % segment;
    uint lo = slice * blocks / slices, hi = (slice + 1) * blocks / slices, digit = 0;
    if (cell / block < hi - lo)
      digit = byte_value(a + cfg.v[0], ((poly * blocks + lo) * block) + cell);
    packed |= digit << (8 * j);
  }
  out[cfg.v[3] + word] = packed;
}

// The cyclic image adds the high half; the negacyclic image subtracts it.
kernel void ring_quotient(ARGS, uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(error, memory_order_relaxed) || i >= cfg.v[7])
    return;
  Scalar twice = scalar(a + cfg.v[0], i) - scalar(b + cfg.v[1], i);
  Scalar inverse_two = Scalar{uint4(0x80002c05u, 0xffffffffu, 0xffffffffu, 0x7fffffffu)};
  store(out + cfg.v[3], i, twice * inverse_two);
}
