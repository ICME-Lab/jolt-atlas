using F = jolt::Fp128<0xffffa7f7u>;
constant uint lanes = 64;
constant uint missing = 0xffffffffu;

struct Config {
    uint stride;
    uint live;
    uint width;
    uint terms;
    uint round;
    uint sparse;
};

struct Coefficients {
    F a, b, c, d;
};

Coefficients operator+(Coefficients x, Coefficients y) {
    return {x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d};
}

Coefficients cubic(F scale, thread F (&lo)[3], thread F (&hi)[3]) {
    F a = lo[0], b = lo[1], c = lo[2];
    F x = hi[0] - a, y = hi[1] - b, z = hi[2] - c;
    F ab = a * b, xy = x * y, cross = a * y + b * x;
    return {scale * (ab * c), scale * (cross * c + ab * z),
            scale * (xy * c + cross * z), scale * (xy * z)};
}

Coefficients reduce(Coefficients value, threadgroup Coefficients *scratch, uint lane) {
    scratch[lane] = value;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint step = lanes / 2; step != 0; step /= 2) {
        if (lane < step) scratch[lane] = scratch[lane] + scratch[lane + step];
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    Coefficients sum = scratch[0];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return sum;
}

F fold(F a, F b, F r) { return a + (b - a) * r; }

constant ulong iota[24] = {
    0x0000000000000001ul, 0x0000000000008082ul, 0x800000000000808aul,
    0x8000000080008000ul, 0x000000000000808bul, 0x0000000080000001ul,
    0x8000000080008081ul, 0x8000000000008009ul, 0x000000000000008aul,
    0x0000000000000088ul, 0x0000000080008009ul, 0x000000008000000aul,
    0x000000008000808bul, 0x800000000000008bul, 0x8000000000008089ul,
    0x8000000000008003ul, 0x8000000000008002ul, 0x8000000000000080ul,
    0x000000000000800aul, 0x800000008000000aul, 0x8000000080008081ul,
    0x8000000000008080ul, 0x0000000080000001ul, 0x8000000080008008ul,
};
constant ushort rho[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
    25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
};

ulong rot(ulong word, uint n) { return (word << n) | (word >> ((64 - n) & 63)); }

void keccak(thread ulong (&s)[25]) {
    for (uint round = 0; round < 24; ++round) {
        ulong parity[5], moved[25];
        for (uint x = 0; x < 5; ++x)
            parity[x] = s[x] ^ s[x+5] ^ s[x+10] ^ s[x+15] ^ s[x+20];
        for (uint y = 0; y < 5; ++y) {
            for (uint x = 0; x < 5; ++x) {
                uint i = x + 5*y;
                ulong theta = parity[(x+4)%5] ^ rot(parity[(x+1)%5], 1);
                moved[y + 5*((2*x + 3*y)%5)] = rot(s[i] ^ theta, rho[i]);
            }
        }
        for (uint y = 0; y < 25; y += 5)
            for (uint x = 0; x < 5; ++x)
                s[y+x] = moved[y+x] ^ (~moved[y+(x+1)%5] & moved[y+(x+2)%5]);
        s[0] ^= iota[round];
    }
}

F record(Coefficients coeff, uint round, device ulong *state,
         device F *points, device F *messages, device ulong *nonces) {
    F values[4] = {coeff.a, coeff.b, coeff.c, coeff.d};
    for (uint i = 0; i < 4; ++i) messages[4*round+i] = values[i];
    ulong digest[25];
    ulong nonce = 0;
    for (; nonce < 512; ++nonce) {
        for (uint i = 0; i < 25; ++i) digest[i] = 0;
        for (uint i = 0; i < 4; ++i) {
            digest[i] = state[i];
            ulong2 limbs = as_type<ulong2>(values[i].limb);
            digest[4+2*i] = limbs.x;
            digest[5+2*i] = limbs.y;
        }
        digest[12] = nonce;
        digest[13] = 6;
        digest[16] = 1ul << 63;
        keccak(digest);
        if ((digest[2] & 3) == 0) break;
    }
    for (uint i = 0; i < 4; ++i) state[i] = digest[i];
    F r = F::from_u128(ulong2(digest[0], digest[1]));
    points[round] = r;
    nonces[round] = nonce;
    return r;
}

kernel void partials(device const F *src [[buffer(0)]],
                     device F *dst [[buffer(1)]],
                     device const uint *factors [[buffer(2)]],
                     device const F *scales [[buffer(3)]],
                     device const F *points [[buffer(4)]],
                     device F *out [[buffer(5)]],
                     device const uchar *addresses [[buffer(6)]],
                     device const F *weights [[buffer(7)]],
                     constant Config &cfg [[buffer(8)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    uint half_rows = cfg.live / 2;
    bool address_round = cfg.sparse && cfg.round < 4;
    uint pairs = address_round ? cfg.stride : half_rows;
    uint tiles = (pairs + lanes - 1) / lanes;
    uint term = group / tiles;
    uint i = (group % tiles) * lanes + lane;
    Coefficients coeff{};
    if (i < pairs) {
        F lo[3], hi[3];
        uint first_pair = missing;
        bool intersects = true;
        for (uint f = 0; f < 3; ++f) {
            uint col = factors[4*term+f];
            if (col == missing) {
                lo[f] = hi[f] = F::one();
                continue;
            }
            uint j = col * cfg.stride + i;
            bool write = (factors[4*term+3] & (1u << f)) != 0;
            if (address_round) {
                // Each factor is nonzero in at most one remaining address pair.
                // Their product vanishes unless those pairs coincide.
                uchar selected = addresses[j];
                uint pair = uint(selected) >> (cfg.round + 1);
                intersects &= selected < 16 && (first_pair == missing || first_pair == pair);
                first_pair = pair;
                F weight = selected < 16 ? weights[selected] : F::zero();
                bool upper = (uint(selected) >> cfg.round) & 1u;
                lo[f] = upper ? F::zero() : weight;
                hi[f] = upper ? weight : F::zero();
            } else {
                if (cfg.sparse && cfg.round == 4) {
                    uchar a = addresses[j], b = addresses[j+half_rows];
                    lo[f] = a < 16 ? weights[a] : F::zero();
                    hi[f] = b < 16 ? weights[b] : F::zero();
                } else {
                    lo[f] = src[j];
                    hi[f] = src[j+half_rows];
                    if (cfg.round != 0) {
                        F previous = points[cfg.round-1];
                        lo[f] = fold(lo[f], src[j+cfg.live], previous);
                        hi[f] = fold(hi[f], src[j+cfg.live+half_rows], previous);
                    }
                }
                if (cfg.round != 0 && write) {
                    dst[j] = lo[f];
                    dst[j+half_rows] = hi[f];
                }
            }
        }
        if (intersects) {
            F scale = scales[term];
            if (address_round && first_pair == missing)
                scale = mul_u64(scale, 1u << (3 - cfg.round));
            coeff = cubic(scale, lo, hi);
        }
    }
    threadgroup Coefficients scratch[lanes];
    Coefficients sum = reduce(coeff, scratch, lane);
    if (lane == 0) {
        out[4*group] = sum.a;
        out[4*group+1] = sum.b;
        out[4*group+2] = sum.c;
        out[4*group+3] = sum.d;
    }
}

kernel void challenge(device const F *parts [[buffer(0)]],
                      device ulong *state [[buffer(1)]],
                      device F *points [[buffer(2)]],
                      device F *messages [[buffer(3)]],
                      device ulong *nonces [[buffer(4)]],
                      device F *weights [[buffer(5)]],
                      constant Config &cfg [[buffer(6)]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint pairs = cfg.sparse && cfg.round < 4 ? cfg.stride : cfg.live / 2;
    uint count = ((pairs + lanes - 1) / lanes) * cfg.terms;
    Coefficients sum{};
    for (uint i = lane; i < count; i += lanes)
        sum = sum + Coefficients{parts[4*i], parts[4*i+1], parts[4*i+2], parts[4*i+3]};
    threadgroup Coefficients scratch[lanes];
    sum = reduce(sum, scratch, lane);
    if (lane == 0) {
        F r = record(sum, cfg.round, state, points, messages, nonces);
        if (cfg.sparse && cfg.round < 4)
            for (uint b = 0; b < 16; ++b)
                weights[b] = weights[b] * ((b >> cfg.round) & 1u ? r : F::one() - r);
    }
}

kernel void tail(device const F *src [[buffer(0)]],
                 device const uint *factors [[buffer(1)]],
                 device const F *scales [[buffer(2)]],
                 device ulong *state [[buffer(3)]],
                 device F *points [[buffer(4)]],
                 device F *messages [[buffer(5)]],
                 device ulong *nonces [[buffer(6)]],
                 device F *out [[buffer(7)]],
                 constant Config &cfg [[buffer(8)]],
                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup F values[16][lanes];
    threadgroup Coefficients scratch[lanes];
    threadgroup F r;
    if (lane < cfg.live) {
        for (uint col = 0; col < cfg.width; ++col) {
            uint i = col * cfg.stride + lane;
            F v = src[i];
            if (cfg.round != 0) v = fold(v, src[i+cfg.live], points[cfg.round-1]);
            values[col][lane] = v;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint n = cfg.live/2, round = cfg.round; n != 0; n /= 2, ++round) {
        Coefficients sum{};
        if (lane < n) {
            for (uint term = 0; term < cfg.terms; ++term) {
                F lo[3], hi[3];
                for (uint f = 0; f < 3; ++f) {
                    uint col = factors[4*term+f];
                    lo[f] = col == missing ? F::one() : values[col][lane];
                    hi[f] = col == missing ? F::one() : values[col][lane+n];
                }
                sum = sum + cubic(scales[term], lo, hi);
            }
        }
        sum = reduce(sum, scratch, lane);
        if (lane == 0) r = record(sum, round, state, points, messages, nonces);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (lane < n) {
            for (uint col = 0; col < cfg.width; ++col)
                values[col][lane] = fold(values[col][lane], values[col][lane+n], r);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (lane < cfg.width) out[lane] = values[lane][0];
}

struct Evaluation { uint stride, width, rounds; };

kernel void evaluate(device const F *src [[buffer(0)]],
                     device const F *points [[buffer(1)]],
                     device F *out [[buffer(2)]],
                     constant Evaluation &cfg [[buffer(3)]],
                     uint col [[thread_position_in_grid]]) {
    if (col >= cfg.width) return;
    uint i = col * cfg.stride;
    out[col] = fold(src[i], src[i+1], points[cfg.rounds-1]);
}
