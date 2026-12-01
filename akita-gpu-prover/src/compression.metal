constant uint compression_tile = 16;

// Bit-major digits of -source. Each set bit represents a digit of -1.
kernel void compression_digits(device const F *source [[buffer(0)]],
                               device F *digits [[buffer(1)]],
                               constant uint *shape [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    digits[i] = sub(F(0), source[i]);
}

F carry_limbs(ulong4 v) {
    for (uint j = 0; j < 3; ++j) v[j+1] += v[j] >> 32;
    ulong tail = (v[3] >> 32) * offset;
    return add(canonical(F(v)), F(uint(tail), uint(tail >> 32), 0, 0));
}

kernel void compression_parts(device const F *digits [[buffer(0)]],
                              device const F *key [[buffer(1)]],
                              device F *parts [[buffer(2)]],
                              constant uint *shape [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    uint count = shape[0], dim = shape[1], tile = i / dim, coefficient = i % dim;
    uint rows = 128 * count / dim;
    ulong4 low = {}, high = {};
    for (uint row = tile*compression_tile; row < min(rows, (tile+1)*compression_tile); ++row) {
        uint bit = row*dim / count;
        uint base = row*dim % count;
        for (uint j = 0; j < dim; ++j) {
            uint k = (coefficient + dim - j) & (dim - 1);
            F words = digits[base + k];
            ulong4 value = ulong4(key[row*dim + j]) * ulong((words[bit / 32] >> (bit % 32)) & 1);
            if (j <= coefficient) low += value;
            else high += value;
        }
    }
    F wrapped = carry_limbs(high);
    parts[2*i] = sub(wrapped, carry_limbs(low));
    parts[2*i+1] = sub(F(0), wrapped);
}

kernel void compression_finish(device const F *parts [[buffer(0)]],
                               device F *image [[buffer(1)]],
                               device F *quotient [[buffer(2)]],
                               constant uint *shape [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    uint count = shape[0], dim = shape[1];
    uint tiles = (128 * count / dim + compression_tile - 1) / compression_tile;
    F value = {}, q = {};
    for (uint tile = 0; tile < tiles; ++tile) {
        uint index = 2*(tile*dim + i);
        value = add(value, parts[index]);
        q = add(q, parts[index+1]);
    }
    image[i] = value;
    quotient[i] = q;
}
