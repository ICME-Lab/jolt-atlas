using F = jolt::Fp128<0xffffa7f7u>;
constant uint width = 64;

kernel void query_columns(device const int *query [[buffer(0)]],
                          device const short *remainder [[buffer(1)]],
                          device F *q [[buffer(2)]],
                          device F *r [[buffer(3)]],
                          constant uint4 &cfg [[buffer(4)]],
                          uint at [[thread_position_in_grid]]) {
    if (at >= cfg.w) return;
    uint token = at % cfg.z, feature = at / cfg.z;
    if (token < cfg.x && feature < cfg.y) {
        uint i = feature*cfg.x + token;
        q[at] = F::from_i64(query[i]);
        r[at] = F::from_i64(remainder[i]);
    } else {
        q[at] = F::zero();
        r[at] = F::zero();
    }
}

kernel void query_evaluate(device const int *query [[buffer(0)]],
                           device const short *remainder [[buffer(1)]],
                           device const F *tokens [[buffer(2)]],
                           device const F *features [[buffer(3)]],
                           device F *sums [[buffer(4)]],
                           constant uint2 &cfg [[buffer(5)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    uint at = group*width + lane;
    F q = F::zero(), r = F::zero();
    if (at < cfg.y) {
        F weight = tokens[at % cfg.x] * features[at / cfg.x];
        q = mul_i64(weight, query[at]);
        r = mul_i64(weight, remainder[at]);
    }
    threadgroup F partial_q[width], partial_r[width];
    partial_q[lane] = q;
    partial_r[lane] = r;
    for (uint span = width/2; span > 0; span >>= 1) {
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (lane < span) {
            partial_q[lane] = partial_q[lane] + partial_q[lane+span];
            partial_r[lane] = partial_r[lane] + partial_r[lane+span];
        }
    }
    if (lane == 0) {
        sums[2*group] = partial_q[0];
        sums[2*group+1] = partial_r[0];
    }
}
