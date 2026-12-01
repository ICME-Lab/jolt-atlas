kernel void witness_span(device const F *input [[buffer(0)]],
                         device char *output [[buffer(1)]],
                         constant uint *shape [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint offset = shape[2], count = shape[4], dimension = shape[5];
    if (shape[0] == 2) {
        uint bit = i/count, coefficient = i%count;
        uint word = input[coefficient][bit/32];
        output[offset+i] = -char((word >> (bit%32)) & 1);
        return;
    }
    uint bits = shape[6], depth = shape[7];
    uint dst = offset + (i/dimension)*dimension*depth + i%dimension;
    uint source = shape[3]+i, local = shape[22], stride = shape[23];
    if (local) source += (i/local)*(stride-local);
    uint words[6];
    biased_words(input[source], shape+8, words);
    for (uint j = 0; j < depth; ++j)
        output[dst+j*dimension] = balanced_digit(words, bits, j);
}

kernel void successor_digits(device const char *witness [[buffer(0)]],
                              device char *out [[buffer(1)]],
                              device atomic_uint *status [[buffer(2)]],
                              constant uint4 &shape [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    uint live = shape.x, bits = shape.y, depth = shape.z, dimension = shape.w;
    int value = i < live ? int(witness[i]) : 0;
    int base = 1 << bits;
    uint at = (i/dimension)*dimension*depth + i%dimension;
    for (uint j = 0; j < depth; ++j) {
        int digit = value & (base-1);
        if (digit >= base/2) digit -= base;
        out[at+j*dimension] = char(digit);
        value = (value-digit) >> bits;
    }
    if (value != 0) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
