// Column-major K16 selectors; 255 encodes an absent one-hot entry.
struct RootShape {
    uint columns, indices, blocks, da, positions, ra, db, rb, slices, bits, depth, width, block_width;
    uint decomposition[14], cyclic, chunks;
};

kernel void inner_image(device const uchar *entries [[buffer(0)]],
                        device const F *key [[buffer(1)]],
                        device F *image [[buffer(2)]],
                        constant RootShape &s [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint coefficient = i % s.da;
    uint row = (i / s.da) % s.ra;
    uint block = (i / (s.da*s.ra)) % s.blocks;
    uint polynomial = i / (s.da*s.ra*s.blocks);
    uint indices_per_position = s.da / 16;
    uint start = block * indices_per_position * s.positions;
    uint live = min(s.indices - start, indices_per_position * s.positions);
    ulong4 positive = {}, negative = {};
    for (uint j = 0; j < live; ++j) {
        uint entry = entries[polynomial*s.indices + start+j];
        if (entry == 255) continue;
        uint shift = (j % indices_per_position)*16 + entry;
        uint lane = (coefficient+s.da-shift) & (s.da-1);
        ulong4 value = ulong4(key[(row*s.positions + j/indices_per_position)*s.da + lane]);
        if (coefficient >= shift) positive += value;
        else negative += value;
    }
    image[i] = sub(carry_limbs(positive), carry_limbs(negative));
}

void biased_words(F value, constant uint *parameters, thread uint *words) {
    bool negative = false;
    for (uint j = 0; j < 4; ++j)
        if (value[j] != parameters[j]) negative = value[j] > parameters[j];
    words[5] = 0;
    ulong carry = 0;
    for (uint j = 0; j < 5; ++j) {
        ulong sum = (j < 4 ? ulong(value[j]) : 0ul) +
                    (negative ? parameters[9+j] : parameters[4+j]) + carry;
        words[j] = uint(sum);
        carry = sum >> 32;
    }
}

char balanced_digit(thread const uint *words, uint bits, uint level) {
    uint bit = level*bits, base = 1u << bits;
    ulong pair = (ulong(words[bit/32+1]) << 32) | words[bit/32];
    return char(int((pair >> (bit%32)) & (base-1)) - int(base/2));
}

kernel void outer_digits(device const F *inner [[buffer(0)]],
                         device char *out [[buffer(1)]],
                         constant RootShape &s [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint capacity = (s.blocks+s.slices-1)/s.slices;
    uint within = i % (s.da*s.ra*capacity);
    uint polynomial = (i / (s.da*s.ra*capacity)) % s.columns;
    uint slice = i / (s.da*s.ra*capacity*s.columns);
    uint start = slice*s.blocks/s.slices, end = (slice+1)*s.blocks/s.slices;
    uint block = within / (s.da*s.ra);
    uint lane = within % (s.da*s.ra);
    F value = {};
    if (start+block < end)
        value = inner[((polynomial*s.blocks+start+block)*s.da*s.ra)+lane];
    uint words[6];
    biased_words(value, s.decomposition, words);
    uint pair = polynomial*capacity+block;
    if (s.chunks > 1) {
        uint chunk = uint((ulong(block+1)*s.chunks-1)/s.blocks);
        uint begin = uint(ulong(chunk)*s.blocks/s.chunks);
        uint end = uint(ulong(chunk+1)*s.blocks/s.chunks);
        pair = s.columns*begin+polynomial*(end-begin)+block-begin;
    }
    uint destination = ((slice*s.width + pair*s.block_width
                         + (lane/s.db)*s.depth)*s.db) + lane%s.db;
    for (uint j = 0; j < s.depth; ++j)
        out[destination+j*s.db] = balanced_digit(words, s.bits, j);

}

constant uint outer_tile = 32;

template<typename U, typename W>
U montgomery(U x, U y, constant uint *table) {
    W t = W(x)*W(y);
    U low = U(t) * U(table[1]);
    U reduced = U((t+W(low)*table[0]) >> 32);
    return select(reduced, reduced-U(table[0]), reduced >= U(table[0]));
}

template<typename U>
U mod_add(U a, U b, uint q) {
    U sum = a+b;
    return select(sum, sum-U(q), sum >= U(q));
}

template<typename U, typename W>
U transform(U value, threadgroup U *scratch, uint lane, uint d, bool inverse,
            constant uint *table) {
    uint logd = 31-clz(d);
    uint reversed = reverse_bits(lane) >> (32-logd);
    scratch[reversed] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < d; h *= 2) {
        uint base = (lane/(2*h))*(2*h)+lane%h;
        U a = scratch[base], b = scratch[base+h];
        uint exponent = (d/h)*(lane%h);
        if (inverse) exponent = (2*d-exponent) & (2*d-1);
        b = montgomery<U,W>(b, U(table[4+exponent]), table);
        U result = lane & h ? mod_add(a, U(table[0])-b, table[0]) : mod_add(a, b, table[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scratch[lane] = result;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return scratch[lane];
}

kernel void outer_key(device const F *key [[buffer(0)]],
                      device uint4 *out [[buffer(1)]],
                      constant uint *tables [[buffer(2)]],
                      constant uint2 &config [[buffer(3)]],
                      uint lane [[thread_index_in_threadgroup]],
                      uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint4 scratch[128];
    uint d = config.x, i = (group/2)*d+lane;
    constant uint *table = tables + (group%2)*(4+2*d);
    uint4 x = montgomery<uint4,ulong4>(key[i], uint4(table[2]), table);
    if (!config.y) x = montgomery<uint4,ulong4>(x, uint4(table[4+lane]), table);
    out[(group*d)+lane] = transform<uint4,ulong4>(x, scratch, lane, d, false, table);
}

kernel void outer_forward(device const char *digits [[buffer(0)]],
                          device uint *out [[buffer(1)]],
                          constant uint *tables [[buffer(2)]],
                          constant uint2 &config [[buffer(3)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint scratch[128];
    uint d = config.x;
    constant uint *table = tables + (group%2)*(4+2*d);
    int digit = digits[(group/2)*d+lane];
    uint x = digit < 0 ? table[0]+uint(digit) : uint(digit);
    x = montgomery<uint,ulong>(x, table[2], table);
    if (!config.y) x = montgomery<uint,ulong>(x, table[4+lane], table);
    out[group*d+lane] = transform<uint,ulong>(x, scratch, lane, d, false, table);
}

kernel void outer_parts(device const uint4 *key [[buffer(0)]],
                        device const uint *digits [[buffer(1)]],
                        device uint4 *parts [[buffer(2)]],
                        constant uint *tables [[buffer(3)]],
                        constant RootShape &s [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    uint d = s.db, tiles = (s.width+outer_tile-1)/outer_tile;
    uint row = (i/(2*d*tiles))%s.rb, slice = i/(2*d*tiles*s.rb);
    uint prime = (i/d)%2, lane = i%d, tile = (i/(2*d))%tiles;
    constant uint *table = tables + prime*(4+2*d);
    uint4 sum = {};
    for (uint col = tile*outer_tile; col < min(s.width, (tile+1)*outer_tile); ++col) {
        uint4 k = key[2*d*(row*s.width+col)+d*prime+lane];
        uint v = digits[2*d*(slice*s.width+col)+d*prime+lane];
        sum = mod_add(sum, montgomery<uint4,ulong4>(k, uint4(v), table), table[0]);
    }
    parts[i] = sum;
}

kernel void outer_inverse(device const uint4 *parts [[buffer(0)]],
                          device uint4 *out [[buffer(1)]],
                          constant uint *tables [[buffer(2)]],
                          constant RootShape &s [[buffer(3)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint4 scratch[128];
    uint d = s.db, prime = group%2, tiles = (s.width+outer_tile-1)/outer_tile;
    constant uint *table = tables + prime*(4+2*d);
    ulong4 sum = {};
    for (uint tile = 0; tile < tiles; ++tile)
        sum += ulong4(parts[2*d*((group/2)*tiles+tile)+d*prime+lane]);
    uint4 value = transform<uint4,ulong4>(uint4(sum % table[0]), scratch, lane, d, true, table);
    if (!s.cyclic)
        value = montgomery<uint4,ulong4>(value, uint4(table[4+((2*d-lane)&(2*d-1))]), table);
    out[group*d+lane] = montgomery<uint4,ulong4>(value, uint4(table[3]), table);
}

kernel void outer_image(device const uint4 *residues [[buffer(0)]],
                        device F *image [[buffer(1)]],
                        constant uint &d [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    constexpr uint p = 2013265921u, q = 1811939329u;
    ulong4 a = ulong4(residues[(i/d)*2*d+i%d]);
    ulong4 b = ulong4(residues[(i/d)*2*d+d+i%d]);
    ulong4 x = a + p * (((b+2ul*q-a)*1811939320ul) % q);
    ulong modulus = ulong(p)*q;
    bool4 high = x > modulus/2;
    image[i] = sub(carry_limbs(select(x, ulong4(0), high)),
                   carry_limbs(select(ulong4(0), modulus-x, high)));
}

kernel void matrix_quotient(device const F *cyclic [[buffer(0)]],
                            device const F *negative [[buffer(1)]],
                            device F *quotient [[buffer(2)]],
                            constant uint &count [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    F v = sub(cyclic[i], negative[i]);
    F shifted = (v >> 1) | (v.yzwx << 31);
    shifted.w = v.w >> 1;
    constexpr uint lo = 0x80002c05u;
    F inverse_two = F(lo, 0xffffffffu, 0xffffffffu, 0x7fffffffu);
    quotient[i] = v.x & 1 ? add(shifted, inverse_two) : shifted;
}
