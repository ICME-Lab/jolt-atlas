
constant uint lanes = 64;
struct Config {
    uint round, pairs, tiles, columns, variables, low_bits, stride, requests, phase, selectors;
};
struct Coefficients { F a, b, c; };

Coefficients total(Coefficients v, threadgroup Coefficients *scratch, uint lane) {
    scratch[lane] = v;
    for (uint span = lanes / 2; span > 0; span >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < span) {
            Coefficients x = scratch[lane], y = scratch[lane+span];
            scratch[lane] = {add(x.a, y.a), add(x.b, y.b), add(x.c, y.c)};
        }
    }
    return lane == 0 ? scratch[0] : v;
}

void public_line(device const uint *end, device const F *points, device const F *factors,
                 device const F *weights, constant Config &cfg, uint column, uint row,
                 thread F &lo, thread F &hi) {
    lo = hi = F(0);
    uint left = cfg.variables - cfg.round - 1;
    uint lower = min(left, cfg.low_bits), upper = left - lower;
    uint low_span = 1u << lower;
    uint high_start = 2u << cfg.low_bits;
    for (uint r = end[column]; r < end[column+1]; ++r) {
        uint start = r * cfg.stride;
        F value = mul(weights[r], factors[start + low_span + (row & (low_span-1))]);
        if (upper != 0) {
            uint i = start + high_start + (1u << upper) + (row >> lower);
            value = mul(value, factors[i]);
        }
        F right = mul(value, points[r * cfg.variables + cfg.round]);
        hi = add(hi, right);
        lo = add(lo, sub(value, right));
    }
}

kernel void coefficients(device const F *input [[buffer(0)]],
                         device F *next [[buffer(1)]],
                         device const uint *end [[buffer(2)]],
                         device const F *points [[buffer(3)]],
                         device const F *factors [[buffer(4)]],
                         device const F *weights [[buffer(5)]],
                         device const F *coin [[buffer(6)]],
                         device Coefficients *partial [[buffer(7)]],
                         constant Config &cfg [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    uint column = group / cfg.tiles;
    uint row = (group % cfg.tiles) * lanes + lane;
    Coefficients out{};
    if (row < cfg.pairs) {
        uint base = (2 * column * cfg.pairs) + row;
        F a, b;
        if (cfg.round == cfg.phase) {
            a = input[base];
            b = input[base+cfg.pairs];
        } else {
            uint src = (4 * column * cfg.pairs) + row;
            F previous = coin[cfg.round-1];
            a = fold(input[src], input[src+2*cfg.pairs], previous);
            b = fold(input[src+cfg.pairs], input[src+3*cfg.pairs], previous);
            next[base] = a;
            next[base+cfg.pairs] = b;
        }

        F lo, hi;
        public_line(end, points, factors, weights, cfg, column, row, lo, hi);
        F da = sub(b, a), dw = sub(hi, lo);
        out = {mul(a, lo), add(mul(da, lo), mul(a, dw)), mul(da, dw)};
    }
    threadgroup Coefficients scratch[lanes];
    out = total(out, scratch, lane);
    if (lane == 0) partial[group] = out;
}

F prefix_weight(device const F *coins, uint bits, uint prefix) {
    F weight = one;
    for (uint i = 0; i < bits; ++i) {
        F r = coins[i];
        weight = mul(weight, (prefix >> (bits-i-1)) & 1 ? r : sub(one, r));
    }
    return weight;
}

kernel void selector_coefficients(device const uchar *input [[buffer(0)]],
                                  device F *next [[buffer(1)]],
                                  device const uint *end [[buffer(2)]],
                                  device const F *points [[buffer(3)]],
                                  device const F *factors [[buffer(4)]],
                                  device const F *weights [[buffer(5)]],
                                  device const F *coins [[buffer(6)]],
                                  device Coefficients *partial [[buffer(7)]],
                                  constant Config &cfg [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    uint column = group / cfg.tiles, row = (group % cfg.tiles)*lanes + lane;
    uint prefixes = 1u << cfg.round, span = cfg.pairs / 16;
    threadgroup F prefix[16];
    if (lane < prefixes) prefix[lane] = prefix_weight(coins, cfg.round, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Coefficients out{};
    if (row < span) {
        for (uint i = 0; i < 2*prefixes; ++i) {
            uint index = i*span+row;
            if (index >= cfg.selectors) continue;
            uint digit = input[column*cfg.selectors+index];
            if (digit >= 16) continue;
            F lo, hi;
            public_line(end, points, factors, weights, cfg, column, 16*row+digit, lo, hi);
            F w = prefix[i/2];
            F a = mul(w, lo), b = mul(w, sub(hi, lo));
            if (i & 1) {
                out.b = add(out.b, a);
                out.c = add(out.c, b);
            } else {
                out.a = add(out.a, a);
                out.b = add(out.b, sub(b, a));
                out.c = sub(out.c, b);
            }
        }
    }
    threadgroup Coefficients scratch[lanes];
    out = total(out, scratch, lane);
    if (lane == 0) partial[group] = out;
}

kernel void selector_fold(device const uchar *input [[buffer(0)]],
                          device const F *coins [[buffer(1)]],
                          device F *output [[buffer(2)]],
                          constant Config &cfg [[buffer(3)]],
                          uint i [[thread_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    uint rows = 2*cfg.pairs, span = rows/16, prefixes = 1u << cfg.round;
    threadgroup F prefix[16];
    if (lane < prefixes) prefix[lane] = prefix_weight(coins, cfg.round, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= rows*cfg.columns) return;
    uint column = i/rows, row = i%rows, digit = row%16;
    F value = {};
    for (uint p = 0; p < prefixes; ++p) {
        uint index = p*span + row/16;
        if (index < cfg.selectors && input[column*cfg.selectors+index] == digit)
            value = add(value, prefix[p]);
    }
    output[i] = value;
}

constant uchar shifts[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
};
constant ulong constants[24] = {
    0x0000000000000001ul, 0x0000000000008082ul, 0x800000000000808aul, 0x8000000080008000ul,
    0x000000000000808bul, 0x0000000080000001ul, 0x8000000080008081ul, 0x8000000000008009ul,
    0x000000000000008aul, 0x0000000000000088ul, 0x0000000080008009ul, 0x000000008000000aul,
    0x000000008000808bul, 0x800000000000008bul, 0x8000000000008089ul, 0x8000000000008003ul,
    0x8000000000008002ul, 0x8000000000000080ul, 0x000000000000800aul, 0x800000008000000aul,
    0x8000000080008081ul, 0x8000000000008080ul, 0x0000000080000001ul, 0x8000000080008008ul,
};

ulong rotate64(ulong x, uint size) {
    return (x << size) | (x >> ((64-size) & 63));
}

void keccak(thread ulong *lanes_) {
    for (uint round = 0; round < 24; ++round) {
        ulong parity[5] = {}, mixed[25];
        for (uint i = 0; i < 25; ++i) parity[i%5] ^= lanes_[i];
        for (uint i = 0; i < 25; ++i) {
            uint x = i % 5, y = i / 5;
            ulong v = lanes_[i] ^ parity[(x+4)%5] ^ rotate64(parity[(x+1)%5], 1);
            mixed[y + 5*((2*x+3*y)%5)] = rotate64(v, shifts[i]);
        }
        for (uint i = 0; i < 25; ++i) {
            uint x = i % 5, base = i - x;
            lanes_[i] = mixed[i] ^ (~mixed[base+(x+1)%5] & mixed[base+(x+2)%5]);
        }
        lanes_[0] ^= constants[round];
    }
}

bool sample(device ulong *state, device F *coin, device F *message,
            uint round, Coefficients c) {
    ulong2 a = as_type<ulong2>(c.a), b = as_type<ulong2>(c.b), d = as_type<ulong2>(c.c);
    for (ulong nonce = 0; nonce < 512; ++nonce) {
        // SHA3-256 over the fixed 112-byte round record used by the verifier.
        ulong s[25] = {0x2f746e656d676573ul, 0x31762f646e756f72ul,
                       state[0], state[1], state[2], state[3], round,
                       a.x, a.y, b.x, b.y, d.x, d.y, nonce, 6ul, 0ul, 1ul << 63};
        keccak(s);
        if (s[2] & 3ul) continue;
        for (uint i = 0; i < 4; ++i) state[i] = s[i];
        *coin = canonical(as_type<F>(ulong2(s[0], s[1])));
        message[0] = c.a;
        message[1] = c.b;
        message[2] = c.c;
        message[3] = F(uint(nonce), 0, 0, 0);
        return true;
    }
    return false;
}

kernel void challenge(device const Coefficients *partial [[buffer(0)]],
                       device const F *points [[buffer(1)]],
                       device F *weights [[buffer(2)]],
                       device F *coin [[buffer(3)]],
                       device ulong *state [[buffer(4)]],
                       device F *messages [[buffer(5)]],
                       device uint *error [[buffer(6)]],
                       constant Config &cfg [[buffer(7)]],
                       uint lane [[thread_index_in_threadgroup]]) {
    Coefficients out{};
    for (uint i = lane; i < cfg.tiles * cfg.columns; i += lanes) {
        Coefficients x = partial[i];
        out = {add(out.a, x.a), add(out.b, x.b), add(out.c, x.c)};
    }
    threadgroup Coefficients scratch[lanes];
    out = total(out, scratch, lane);
    if (lane == 0 && !sample(state, coin+cfg.round, messages+4*cfg.round, cfg.round, out)) {
        coin[cfg.round] = F(0);
        *error = 1;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    F r = coin[cfg.round];
    for (uint i = lane; i < cfg.requests; i += lanes) {
        F q = points[i*cfg.variables+cfg.round];
        F factor = fold(sub(one, q), q, r);
        weights[i] = mul(weights[i], factor);
    }
}

kernel void terminal(device const F *input [[buffer(0)]],
                      device const F *coin [[buffer(1)]],
                      device F *output [[buffer(2)]],
                      constant uint2 &cfg [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < cfg.y)
        output[i] = cfg.x == 0 ? input[i] : fold(input[i*2], input[i*2+1], coin[cfg.x-1]);
}
