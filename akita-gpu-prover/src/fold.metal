struct FoldShape {
    uint columns, indices, blocks, ring, positions, retained, chunks, bits, depth, bound, rank;
};

int signed_term(uint word) {
    return int(as_type<short>(ushort(word >> 16)));
}

kernel void fold_response(device const uchar *source [[buffer(0)]],
                          device const uint *end [[buffer(1)]],
                          device const uint *terms [[buffer(2)]],
                          device int *response [[buffer(3)]],
                          device char *digits [[buffer(4)]],
                          device atomic_uint *status [[buffer(5)]],
                          constant FoldShape &s [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    uint lane = i%s.ring, position = (i/s.ring)%s.positions;
    uint chunk = i/(s.ring*s.positions), ratio = s.ring/s.retained;
    uint first = uint(ulong(chunk)*s.blocks/s.chunks);
    uint last = uint(ulong(chunk+1)*s.blocks/s.chunks);
    int sum = 0;
    for (uint column = 0; column < s.columns; ++column) {
        for (uint block = first; block < last; ++block) {
            uint pair = column*s.blocks + block;
            uint start = (block*s.positions+position)*(s.ring/16);
            if (start >= s.indices) continue;
            for (uint j = end[pair]; j < end[pair+1]; ++j) {
                uint word = terms[j], shift = (word & 65535)*ratio;
                uint k = (lane+s.ring-shift)&(s.ring-1), index = start+k/16;
                if (index < s.indices && source[column*s.indices+index] == k%16) {
                    int coefficient = signed_term(word);
                    sum += lane < shift ? -coefficient : coefficient;
                }
            }
        }
    }

    int base = 1 << s.bits;
    long value = sum;
    for (uint j = 0; j < s.depth; ++j) {
        int digit = int(value & (base-1));
        if (digit >= base/2) digit -= base;
        digits[((i/s.ring)*s.depth+j)*s.ring+lane] = char(digit);
        value = (value-digit) >> s.bits;
    }
    response[i] = sum;
    if (abs(sum) > s.bound || value != 0)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

kernel void fold_consistency(device const F *partials [[buffer(0)]],
                             device const F *weights [[buffer(1)]],
                             device const uint *end [[buffer(2)]],
                             device const uint *terms [[buffer(3)]],
                             device const int *response [[buffer(4)]],
                             device F *quotients [[buffer(5)]],
                             device atomic_uint *status [[buffer(6)]],
                             constant FoldShape &s [[buffer(7)]],
                             uint lane [[thread_position_in_grid]]) {
    F low = {}, high = {}, packed = {};
    for (uint pair = 0; pair < s.columns*s.blocks; ++pair) {
        for (uint j = end[pair]; j < end[pair+1]; ++j) {
            uint word = terms[j], shift = word&65535;
            uint index = (lane+s.retained-shift)&(s.retained-1);
            F value = partials[pair*s.retained+index];
            int coeff = signed_term(word);
            if (abs(coeff) == 2) value = add(value, value);
            if (coeff < 0) value = sub(F(0), value);
            if (lane < shift) high = add(high, value);
            else low = add(low, value);
        }
    }
    uint ratio = s.ring/s.retained;
    for (uint pos = 0; pos < s.positions; ++pos) {
        for (uint k = 0; k < ratio; ++k) {
            int sum = response[pos*s.ring+lane*ratio+k];
            F term = mul(weights[pos*ratio+k], F(abs(sum), 0, 0, 0));
            packed = sum < 0 ? sub(packed, term) : add(packed, term);
        }
    }
    quotients[lane] = high;
    if (any(sub(low, high) != packed))
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
}

kernel void fold_total(device const int *response [[buffer(0)]],
                       device int *out [[buffer(1)]],
                       constant FoldShape &s [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    int sum = 0;
    for (uint chunk = 0; chunk < s.chunks; ++chunk)
        sum += response[chunk*s.positions*s.ring+i];
    out[i] = sum;
}

struct Ordinary { F low, high; };

constant uint dot_tile = 256, pair_tile = 32;

kernel void fold_a_parts(device const F *matrix [[buffer(0)]],
                         device const F *inner [[buffer(1)]],
                         device const uint *end [[buffer(2)]],
                         device const uint *terms [[buffer(3)]],
                         device const int *response [[buffer(4)]],
                         device Ordinary *parts [[buffer(5)]],
                         constant FoldShape &s [[buffer(6)]],
                         uint i [[thread_position_in_grid]]) {
    uint lane = i%s.ring, row = (i/s.ring)%s.rank, tile = i/(s.ring*s.rank);
    uint ratio = s.ring/s.retained, pairs = s.columns*s.blocks, extent = s.positions*s.ring;
    Ordinary result{};
    uint first = tile*dot_tile;
    for (uint j = first; j < min(extent, first+dot_tile); ++j) {
        uint exponent = j%s.ring;
        uint source = (j-exponent) + ((lane+s.ring-exponent)&(s.ring-1));
        int weight = response[source];
        if (weight == 0) continue;
        F term = carry_limbs(ulong4(matrix[row*extent+j])*ulong(abs(weight)));
        if (weight > 0) term = sub(F(0), term);
        if (lane < exponent) result.high = add(result.high, term);
        else result.low = add(result.low, term);
    }
    uint start = tile*pair_tile;
    for (uint p = start; p < min(pairs, start+pair_tile); ++p) {
        for (uint j = end[p]; j < end[p+1]; ++j) {
            uint word = terms[j], shift = (word&65535)*ratio;
            F value = inner[(p*s.rank+row)*s.ring+((lane+s.ring-shift)&(s.ring-1))];
            int coefficient = signed_term(word);
            if (abs(coefficient) == 2) value = add(value, value);
            if (coefficient < 0) value = sub(F(0), value);
            if (lane < shift) result.high = add(result.high, value);
            else result.low = add(result.low, value);
        }
    }
    parts[i] = result;
}

kernel void fold_a_finish(device const Ordinary *parts [[buffer(0)]],
                          device F *quotients [[buffer(1)]],
                          device atomic_uint *status [[buffer(2)]],
                          constant FoldShape &s [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    uint size = s.ring*s.rank;
    uint tiles = max((s.positions*s.ring+dot_tile-1)/dot_tile,
                    (s.columns*s.blocks+pair_tile-1)/pair_tile);
    Ordinary result{};
    for (uint j = 0; j < tiles; ++j) {
        Ordinary p = parts[j*size+i];
        result.low = add(result.low, p.low);
        result.high = add(result.high, p.high);
    }
    quotients[s.retained+i] = result.high;
    if (any(result.low != result.high))
        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
}
