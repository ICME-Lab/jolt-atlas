struct OpeningShape {
    uint columns, indices, blocks, ring, positions, retained;
};

kernel void opening_partials(device const uchar *source [[buffer(0)]],
                             device const F *weights [[buffer(1)]],
                             device F *partials [[buffer(2)]],
                             constant OpeningShape &s [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    uint lane = i % s.retained, block = (i / s.retained) % s.blocks;
    uint column = i / (s.retained*s.blocks), ratio = s.ring/s.retained;
    uint first = lane*ratio, last = first+ratio;
    uint start = block*s.positions*(s.ring/16);
    F result = {};
    for (uint p = 0; p < s.positions; ++p) {
        uint base = start+p*(s.ring/16);
        if (base >= s.indices) break;
        for (uint k = first/16; k <= (last-1)/16 && base+k < s.indices; ++k) {
            uint digit = source[column*s.indices+base+k];
            uint a = 16*k+digit;
            if (digit < 16 && a >= first && a < last)
                result = add(result, weights[p*ratio+a-first]);
        }
    }
    partials[i] = result;
}

kernel void opening_evaluations(device const F *weights [[buffer(0)]],
                                device const F *partials [[buffer(1)]],
                                device F *out [[buffer(2)]],
                                constant OpeningShape &s [[buffer(3)]],
                                uint column [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    uint inner = s.positions*(s.ring/s.retained), length = s.blocks*s.retained;
    F result = {};
    for (uint i = lane; i < length; i += lanes) {
        F a = weights[inner+i%s.retained];
        F b = weights[inner+s.retained+i/s.retained];
        result = add(result, mul(partials[column*length+i], mul(a, b)));
    }
    threadgroup F scratch[lanes];
    scratch[lane] = result;
    for (uint step = lanes/2; step > 0; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) scratch[lane] = add(scratch[lane], scratch[lane+step]);
    }
    if (lane == 0) out[column] = scratch[0];
}
