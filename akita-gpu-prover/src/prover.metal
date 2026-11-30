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
  return Scalar::from_u64(byte_value(p + offset, i / 16) == i % 16);
}
inline void flag(device atomic_uint *p, uint v) {
  atomic_fetch_or_explicit(p, v, memory_order_relaxed);
}
// All callers use fresh output allocations. No shader launches host work.
kernel void projection(ARGS, uint i [[thread_position_in_grid]]) {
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
  store(out + cfg.v[3] + cfg.v[7], i, Scalar::from_u64(rem));
}
kernel void lookup(ARGS, uint i [[thread_position_in_grid]]) {
  if (i >= cfg.v[7])
    return;
  long at = long(int(a[cfg.v[0] + i])) - long(int(cfg.v[12]));
  at = clamp(at, 0l, long(cfg.v[5]) - 1);
  out[cfg.v[3] + i] = b[cfg.v[1] + uint(at)];
}
kernel void combine(ARGS, uint i [[thread_position_in_grid]]) {
  if (i >= cfg.v[7])
    return;
  long v = long(int(a[cfg.v[0] + i])) + long(int(b[cfg.v[1] + i]));
  if (v < -2147483648l || v > 2147483647l)
    flag(error, 2);
  out[cfg.v[3] + i] = uint(v);
}
kernel void onehot(ARGS, uint word [[thread_position_in_grid]]) {
  uint chunks = (cfg.v[12] + 3) / 4, n = cfg.v[13];
  if (word >= (n + 3) / 4)
    return;
  uint packed = 0;
  for (uint k = 0; k < 4; ++k) {
    uint at = 4 * word + k;
    if (at >= n)
      break;
    uint x = a[cfg.v[0] + at / chunks];
    if (x >= (1u << cfg.v[12]))
      flag(error, 4);
    packed |= ((x >> (4 * (at % chunks))) & 15) << (8 * k);
  }
  out[cfg.v[3] + word] = packed;
}
kernel void linear(ARGS, uint i [[thread_position_in_grid]]) {
  if (i < cfg.v[7])
    store(out + cfg.v[3], i,
          value(a, cfg.v[0], i, cfg.v[8]) * scalar(c + cfg.v[2], 0) +
              value(b, cfg.v[1], i, cfg.v[9]) * scalar(c + cfg.v[2], 1));
}
kernel void fold(ARGS, uint i [[thread_position_in_grid]]) {
  if (i >= cfg.v[7])
    return;
  Scalar l = value(a, cfg.v[0], 2 * i, cfg.v[8]), h = value(a, cfg.v[0], 2 * i + 1, cfg.v[8]);
  store(out + cfg.v[3], i, l + scalar(b + cfg.v[1], 0) * (h - l));
}
kernel void round_coefficients(ARGS, uint i [[thread_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]],
                               uint group [[threadgroup_position_in_grid]]) {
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
  uint n = cfg.v[12], rings = cfg.v[13] / n, prime = g / rings, ring = g % rings,
       stride = 8 + 4 * n;
  device const uint *roots = c + cfg.v[2] + prime * stride;
  uint q = roots[0];
  threadgroup uint v[1024];
  for (uint k = 0; k < 2; ++k) {
    uint at = 2 * t + k, rev = reverse_bits(at) >> (32 - ctz(n));
    v[at] = uint(ulong(residue(a + cfg.v[0], ring * n + rev, q)) * roots[8 + rev] % q);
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
      v[at] = uint(ulong(z) * roots[8 + rev] % q);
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
      remainders[2 * prime + k] = uint((ulong(v[at]) * roots[1] % q) * roots[8 + 3 * n + at] % q);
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
