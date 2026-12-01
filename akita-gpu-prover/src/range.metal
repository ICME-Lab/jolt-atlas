struct RangeShape { uint round, pairs, live, columns, degree, low_bits, variables; };
struct RangePoly { F v[4]; };

F range_value(device const uchar *digits, constant F *lookup, uint index, uint column,
              constant RangeShape &s) {
    return lookup[column*256 + (index < s.live ? uint(digits[index]) : 0)];
}

void range_sum(RangePoly result, threadgroup RangePoly *scratch, device RangePoly *partial,
               uint tile, uint lane, uint degree) {
    scratch[lane] = result;
    for (uint stride = 32; stride; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride)
            for (uint j = 0; j < degree; ++j)
                scratch[lane].v[j] = add(scratch[lane].v[j], scratch[lane+stride].v[j]);
    }
    if (lane == 0) partial[tile] = scratch[0];
}

kernel void range_first(device const char *digits [[buffer(0)]],
                         device const F *eq [[buffer(1)]],
                         device const RangePoly *pairs [[buffer(2)]],
                         device RangePoly *partial [[buffer(3)]],
                         device atomic_uint *failed [[buffer(4)]],
                         constant uint *shape [[buffer(5)]],
                         uint i [[thread_position_in_grid]],
                         uint tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    uint count = shape[0], live = shape[1], degree = shape[2], variables = shape[3], classes = shape[4];
    RangePoly result{};
    if (i < count) {
        int a = 2*i < live ? digits[2*i] : 0;
        int b = 2*i+1 < live ? digits[2*i+1] : 0;
        uint x = a < 0 ? -a-1 : a, y = b < 0 ? -b-1 : b;
        if (max(x,y) >= classes) {
            atomic_fetch_or_explicit(failed, 1u, memory_order_relaxed);
        } else if (x != y) {
            uint low_bits = variables/2, lo = low_bits ? low_bits-1 : 0;
            uint hi = variables-1-lo, span = 1u << lo;
            F weight = mul(eq[span+(i&(span-1))], eq[(2u<<low_bits)+(1u<<hi)+(i>>lo)]);
            RangePoly line = pairs[x*classes+y];
            for (uint j = 0; j < degree; ++j) result.v[j] = mul(line.v[j], weight);
        }
    }
    threadgroup RangePoly scratch[64];
    range_sum(result, scratch, partial, tile, lane, degree);
}

RangePoly range_line(thread const F *a, thread const F *d, constant F *weights,
                     uint columns, uint degree) {
    F accum[5] = {};
    if (columns == 1) {
        // Substitute a+dX into the public leaf polynomial using Horner's rule.
        accum[0] = weights[degree];
        for (uint j = 1; j <= degree; ++j) {
            for (uint h = j; h > 0; --h)
                accum[h] = add(mul(accum[h], a[0]), mul(accum[h-1], d[0]));
            accum[0] = add(mul(accum[0], a[0]), weights[degree-j]);
        }
    } else {
        for (uint parent = 0; parent < columns/degree; ++parent) {
            F poly[5] = {weights[parent]};
            for (uint j = 0; j < degree; ++j) {
                uint at = parent*degree+j;
                for (uint h = j+1; h > 0; --h)
                    poly[h] = add(mul(poly[h], a[at]), mul(poly[h-1], d[at]));
                poly[0] = mul(poly[0], a[at]);
            }
            for (uint j = 1; j <= degree; ++j) accum[j] = add(accum[j], poly[j]);
        }
    }
    return {{accum[1], accum[2], accum[3], accum[4]}};
}

kernel void range_coefficients(device const uchar *digits [[buffer(0)]],
                               device const F *current [[buffer(1)]],
                               device F *next [[buffer(2)]],
                               device const F *eq [[buffer(3)]],
                               constant F *lookup [[buffer(4)]],
                               constant F *weights [[buffer(5)]],
                               device RangePoly *partial [[buffer(6)]],
                               device const F *coin [[buffer(7)]],
                               constant RangeShape &s [[buffer(8)]],
                               uint i [[thread_position_in_grid]],
                               uint tile [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    RangePoly result{};
    if (i < s.pairs) {
        F previous = *coin;
        F a[8], d[8];
        bool active = false;
        for (uint j = 0; j < s.columns; ++j) {
            uint k = 2*i, src = (4*i)*s.columns+j;
            F b;
            if (s.round == 1) {
                a[j] = fold(range_value(digits, lookup, 4*i, j, s),
                            range_value(digits, lookup, 4*i+1, j, s), previous);
                b = fold(range_value(digits, lookup, 4*i+2, j, s),
                         range_value(digits, lookup, 4*i+3, j, s), previous);
            } else {
                a[j] = fold(current[src], current[src+s.columns], previous);
                b = fold(current[src+2*s.columns], current[src+3*s.columns], previous);
            }
            next[k*s.columns+j] = a[j];
            next[(k+1)*s.columns+j] = b;
            d[j] = sub(b, a[j]);
            active |= any(d[j] != F(0));
        }
        if (active) {
            uint left = s.variables-s.round-1;
            uint lo = s.low_bits > s.round+1 ? s.low_bits-s.round-1 : 0;
            uint hi = left-lo, span = 1u << lo;
            F eq_value = mul(eq[span+(i&(span-1))],
                             eq[(2u<<s.low_bits)+(1u<<hi)+(i>>lo)]);
            result = range_line(a, d, weights, s.columns, s.degree);
            for (uint j = 0; j < s.degree; ++j) result.v[j] = mul(result.v[j], eq_value);
        }
    }
    threadgroup RangePoly scratch[64];
    range_sum(result, scratch, partial, tile, lane, s.degree);
}

kernel void range_total(device const RangePoly *partial [[buffer(0)]],
                        device F *out [[buffer(1)]],
                        constant uint2 &shape [[buffer(2)]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup F scratch[64];
    for (uint j = 0; j < shape.y; ++j) {
        F value = {};
        for (uint i = lane; i < shape.x; i += 64) value = add(value, partial[i].v[j]);
        scratch[lane] = value;
        for (uint stride = 32; stride; stride >>= 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < stride) scratch[lane] = add(scratch[lane], scratch[lane+stride]);
        }
        if (lane == 0) out[j] = scratch[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void range_terminal(device const uchar *digits [[buffer(0)]],
                            device const F *last [[buffer(1)]],
                            constant F *lookup [[buffer(2)]],
                            device F *out [[buffer(3)]],
                            device const F *coin [[buffer(4)]],
                            constant RangeShape &s [[buffer(5)]],
                            uint j [[thread_position_in_grid]]) {
    F a = s.variables == 1 ? range_value(digits, lookup, 0, j, s) : last[j];
    F b = s.variables == 1 ? range_value(digits, lookup, 1, j, s) : last[s.columns+j];
    out[j] = fold(a, b, *coin);
}

void duplex_write(thread ulong *state, thread uint &written, thread uint &read, ulong word) {
    read = 17;
    if (written == 17) {
        keccak(state);
        written = 0;
    }
    state[written++] = word;
}

ulong duplex_read(thread ulong *state, thread uint &written, thread uint &read) {
    written = 0;
    if (read == 17) {
        keccak(state);
        read = 0;
    }
    return state[read++];
}

struct RangeRound {
    F coefficients[4];
    F coin;
    ulong nonce;
};

kernel void range_challenge(device F *message [[buffer(0)]],
                            device ulong *sponge [[buffer(1)]],
                            device F *coin [[buffer(2)]],
                            device RangeRound *records [[buffer(3)]],
                            device uint *failed [[buffer(4)]],
                            constant uint *config [[buffer(5)]]) {
    uint round = config[0], degree = config[1], bits = config[2];
    ulong state[25];
    for (uint i = 0; i < 25; ++i) state[i] = sponge[i];
    uint written = uint(sponge[25]), read = uint(sponge[26]);
    for (uint i = 0; i < degree; ++i) {
        F value = message[i];
        records[round].coefficients[i] = value;
        ulong2 words = as_type<ulong2>(value);
        duplex_write(state, written, read, words.x);
        duplex_write(state, written, read, words.y);
    }
    ulong nonce = 0;
    if (bits) {
        ulong mask = (1ul << bits)-1, last = ~0ul >> (57-bits);
        while (true) {
            ulong candidate[25];
            for (uint i = 0; i < 25; ++i) candidate[i] = state[i];
            uint a = written, b = read;
            duplex_write(candidate, a, b, nonce);
            if (!(duplex_read(candidate, a, b) & mask)) {
                for (uint i = 0; i < 25; ++i) state[i] = candidate[i];
                written = a;
                read = b;
                break;
            }
            if (nonce == last) {
                *coin = F(0);
                *failed = 1;
                return;
            }
            ++nonce;
        }
    }
    F candidates[2];
    for (uint i = 0; i < 2; ++i) {
        ulong a = duplex_read(state, written, read);
        ulong b = duplex_read(state, written, read);
        candidates[i] = as_type<F>(ulong2(a,b));
    }
    F out = candidates[0];
    if (any(canonical(out) != out)) {
        out = candidates[1];
        if (any(canonical(out) != out)) {
            *coin = F(0);
            *failed = 1;
            return;
        }
    }
    records[round].coin = *coin = out;
    records[round].nonce = nonce;
    for (uint i = 0; i < 25; ++i) sponge[i] = state[i];
    sponge[25] = written;
    sponge[26] = read;
}

// Up to eight digit classes fit the complete second-round table in a small cache.
struct RangePair { F low[2], high[2]; RangePoly poly; };

kernel void range_pairs(device RangePair *table [[buffer(0)]],
                         constant F *lookup [[buffer(1)]],
                         constant F *weights [[buffer(2)]],
                         device const F *coin [[buffer(3)]],
                         constant uint *config [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint classes = config[0], columns = config[1], degree = config[2], pair = classes*classes;
    uint u = i/pair, v = i%pair;
    F a[2] = {}, b[2] = {}, d[2] = {};
    RangePair out{};
    for (uint j = 0; j < columns; ++j) {
        uint base = 256*j;
        a[j] = fold(lookup[base+u/classes], lookup[base+u%classes], *coin);
        b[j] = fold(lookup[base+v/classes], lookup[base+v%classes], *coin);
        d[j] = sub(b[j], a[j]);
        out.low[j] = a[j];
        out.high[j] = b[j];
    }
    out.poly = range_line(a,d,weights,columns,degree);
    table[i] = out;
}

kernel void range_second(device const char *digits [[buffer(0)]],
                          device F *next [[buffer(1)]],
                          device const F *eq [[buffer(2)]],
                          device const RangePair *table [[buffer(3)]],
                          device RangePoly *partial [[buffer(4)]],
                          constant uint *cfg [[buffer(5)]],
                          uint i [[thread_position_in_grid]],
                          uint tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    uint pairs = cfg[0], live = cfg[1], degree = cfg[2], n = cfg[3], classes = cfg[4], columns = cfg[5];
    RangePoly result{};
    if (i < pairs) {
        uint index = 0;
        for (uint j = 0; j < 4; ++j) {
            int digit = 4*i+j < live ? digits[4*i+j] : 0;
            uint cls = digit < 0 ? -digit-1 : digit;
            index = index*classes+min(cls,classes-1);
        }
        RangePair values = table[index];
        uint k = 2*i*columns;
        for (uint j = 0; j < columns; ++j) {
            next[k+j] = values.low[j];
            next[k+columns+j] = values.high[j];
        }
        uint low_bits = n/2, lo = low_bits > 2 ? low_bits-2 : 0;
        uint hi = n-2-lo, span = 1u << lo;
        F weight = mul(eq[span+(i&(span-1))], eq[(2u<<low_bits)+(1u<<hi)+(i>>lo)]);
        for (uint j = 0; j < degree; ++j) result.v[j] = mul(values.poly.v[j], weight);
    }
    threadgroup RangePoly scratch[64];
    range_sum(result, scratch, partial, tile, lane, degree);
}
