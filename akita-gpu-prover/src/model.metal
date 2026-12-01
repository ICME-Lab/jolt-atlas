#include <metal_stdlib>
using namespace metal;

constant uint lanes = 64;
constant uint tile = 16;
constant int scale = 16384;
constant int limit = 1 << 23;

long rounded(long a, ulong d) {
    ulong magnitude = ulong(a < 0 ? -a : a);
    long q = long((magnitude + d/2) / d);
    return a < 0 ? -q : q;
}

int bounded(long value, device atomic_uint *fault) {
    if (value <= -limit || value >= limit) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
        return 0;
    }
    return int(value);
}

ulong integer_root(ulong value) {
    ulong root = 0;
    for (ulong bit = 1ul << 62; bit != 0; bit >>= 2) {
        ulong trial = root + bit;
        root >>= 1;
        if (value >= trial) {
            value -= trial;
            root += bit;
        }
    }
    return root;
}

kernel void embedding(device const int *matrix [[buffer(0)]],
                      device const uint *tokens [[buffer(1)]],
                      device int *out [[buffer(2)]],
                      constant uint2 &shape [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= shape.x * shape.y) return;
    uint f = i / shape.x;
    out[i] = matrix[tokens[i % shape.x] * shape.y + f];
}

kernel void projection(device const int *input [[buffer(0)]],
                       device const int *weight [[buffer(1)]],
                       device int *output [[buffer(2)]],
                       device short *remainder [[buffer(3)]],
                       device atomic_uint *fault [[buffer(4)]],
                       constant uint4 &shape [[buffer(5)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint t = (group % shape.w) * tile + lane % tile;
    uint f = (group / shape.w) * tile + lane / tile;
    uint j = lane % tile, i = lane / tile;
    threadgroup int x[tile][tile], w[tile][tile];
    long sum = 0;
    for (uint base = 0; base < shape.y; base += tile) {
        uint k = base + i;
        x[i][j] = k < shape.y && t < shape.x ? input[k * shape.x + t] : 0;
        k = base + j;
        w[i][j] = k < shape.y && f < shape.z ? weight[f * shape.y + k] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < tile; ++k)
            sum += long(w[i][k]) * x[k][j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (f < shape.z && t < shape.x) {
        uint dst = f * shape.x + t;
        long q = rounded(sum, scale);
        output[dst] = bounded(q, fault);
        remainder[dst] = short(sum - q * scale);
    }
}

kernel void norm(device const int *input [[buffer(0)]],
                 device const int *weight [[buffer(1)]],
                 device int *output [[buffer(2)]],
                 device atomic_uint *fault [[buffer(3)]],
                 constant uint4 &shape [[buffer(4)]],
                 uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
    uint t = group % shape.x, h = group / shape.x;
    uint origin = h * shape.y * shape.x + t;
    ulong sum = 0;
    for (uint f = lane; f < shape.y; f += lanes) {
        long x = input[origin + f * shape.x];
        sum += ulong(x*x);
    }
    threadgroup ulong sums[lanes];
    sums[lane] = sum;
    for (uint s = lanes/2; s > 0; s >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < s) sums[lane] += sums[lane+s];
    }
    threadgroup ulong denominator;
    if (lane == 0) denominator = max(1ul, integer_root((sums[0] + shape.y/2) / shape.y + shape.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = lane; f < shape.y; f += lanes) {
        uint i = origin + f*shape.x;
        output[i] = bounded(rounded(long(input[i]) * weight[f], denominator), fault);
    }
}

kernel void rotate(device const int *input [[buffer(0)]],
                   device const int *coeff [[buffer(1)]],
                   device int *output [[buffer(2)]],
                   device atomic_uint *fault [[buffer(3)]],
                   constant uint4 &shape [[buffer(4)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= shape.x * shape.y/2 * shape.z) return;
    uint t = i % shape.x, f = i / shape.x, d = shape.y / 2;
    uint j = f/d * shape.y * shape.x + f%d * shape.x + t;
    uint k = j + d * shape.x;
    long x = input[j], y = input[k];
    int c = coeff[t * shape.y + 2*(f%d)], s = coeff[t * shape.y + 2*(f%d)+1];
    output[j] = bounded(rounded(x*c - y*s, scale), fault);
    output[k] = bounded(rounded(y*c + x*s, scale), fault);
}

struct Attention { uint tokens, dim, heads, share, factor; };

kernel void score(device const int *query [[buffer(0)]],
                  device const int *key [[buffer(1)]],
                  device int *scores [[buffer(2)]],
                  device atomic_uint *fault [[buffer(3)]],
                  constant Attention &cfg [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
    uint n = cfg.tokens;
    if (i >= n*n*cfg.heads) return;
    uint k = i%n, t = (i/n)%n, h = i/n/n;
    if (k > t) return;
    uint qbase = h*cfg.dim*n + t;
    uint kbase = (h/cfg.share)*cfg.dim*n + k;
    long total = 0;
    for (uint f = 0; f < cfg.dim; ++f)
        total += long(query[qbase + f*n]) * key[kbase + f*n];
    scores[i] = bounded(rounded(rounded(total, scale) * cfg.factor, scale), fault);
}

kernel void probability(device const int *scores [[buffer(0)]],
                        device const int *table [[buffer(1)]],
                        device int *weights [[buffer(2)]],
                        device ulong *mass [[buffer(3)]],
                        device ushort *address [[buffer(4)]],
                        constant Attention &cfg [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    uint t = row % cfg.tokens, start = row * cfg.tokens;
    threadgroup int maxima[lanes];
    int best = INT_MIN;
    for (uint k = lane; k <= t; k += lanes) best = max(best, scores[start+k]);
    maxima[lane] = best;
    for (uint s = lanes/2; s > 0; s >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < s) maxima[lane] = max(maxima[lane], maxima[lane+s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong sum = 0;
    for (uint k = lane; k <= t; k += lanes) {
        uint index = uint(maxima[0] - scores[start+k] + 32) / 64;
        int v = index < 4096 ? table[index] : 0;
        weights[start+k] = v;
        address[start+k] = ushort(min(index, 4096u));
        sum += uint(v);
    }
    for (uint k = t+1+lane; k < cfg.tokens; k += lanes)
        address[start+k] = 65535;
    threadgroup ulong sums[lanes];
    sums[lane] = sum;
    for (uint s = lanes/2; s > 0; s >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < s) sums[lane] += sums[lane+s];
    }
    if (lane == 0) mass[row] = sums[0];
}

kernel void attend(device const int *weights [[buffer(0)]],
                   device const ulong *mass [[buffer(1)]],
                   device const int *value [[buffer(2)]],
                   device int *output [[buffer(3)]],
                   device atomic_uint *fault [[buffer(4)]],
                   constant Attention &cfg [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    uint n = cfg.tokens;
    if (i >= cfg.dim*cfg.heads*n) return;
    uint t = i%n, f = (i/n)%cfg.dim, h = i/n/cfg.dim;
    uint row = h*n + t, base = ((h/cfg.share)*cfg.dim+f)*n;
    long total = 0;
    for (uint k = 0; k <= t; ++k) total += long(weights[row*n+k]) * value[base+k];
    output[i] = bounded(rounded(total, mass[row]), fault);
}

kernel void add(device const int *left [[buffer(0)]],
                device const int *right [[buffer(1)]],
                device int *out [[buffer(2)]],
                device atomic_uint *fault [[buffer(3)]],
                constant uint &n [[buffer(4)]],
                uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = bounded(long(left[i]) + right[i], fault);
}

kernel void gate(device const int *input [[buffer(0)]],
                 device const int *up [[buffer(1)]],
                 device const int *table [[buffer(2)]],
                 device int *out [[buffer(3)]],
                 device short *remainder [[buffer(4)]],
                 device ushort *address [[buffer(5)]],
                 device atomic_uint *fault [[buffer(6)]],
                 constant uint &n [[buffer(7)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int x = input[i], index = int(rounded(x,64));
    address[i] = ushort(clamp(index+4097, 0, 8194));
    int silu = index < -4096 ? 0 : (index > 4096 ? x : table[index+4096]);
    long raw = long(silu) * up[i], q = rounded(raw,scale);
    out[i] = bounded(q, fault);
    remainder[i] = short(raw-q*scale);
}

long2 best(long2 a, long2 b) {
    return a.x > b.x || (a.x == b.x && a.y < b.y) ? a : b;
}

long2 select_group(long2 value, threadgroup long2 *terms, uint lane) {
    terms[lane] = value;
    for (uint s = lanes/2; s > 0; s >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < s) terms[lane] = best(terms[lane], terms[lane+s]);
    }
    return lane == 0 ? terms[0] : value;
}

kernel void select_tile(device const int *input [[buffer(0)]],
                        device const int *head [[buffer(1)]],
                        device const uint *positions [[buffer(2)]],
                        device long *output [[buffer(3)]],
                        constant uint4 &shape [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    uint id = (group % shape.w)*lanes + lane, t = positions[group / shape.w];
    long2 candidate = long2(LONG_MIN, LONG_MAX);
    if (id < shape.z) {
        long dot = 0;
        for (uint f = 0; f < shape.y; ++f)
            dot += long(input[f*shape.x+t]) * head[id*shape.y+f];
        candidate = long2(rounded(dot, scale), long(id));
    }
    threadgroup long2 terms[lanes];
    long2 selected = select_group(candidate, terms, lane);
    if (lane == 0) { output[2*group] = selected.x; output[2*group+1] = selected.y; }
}

kernel void select_final(device const long *partial [[buffer(0)]],
                         device long *output [[buffer(1)]],
                         constant uint &tiles [[buffer(2)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    long2 candidate = long2(LONG_MIN, LONG_MAX);
    for (uint i = lane; i < tiles; i += lanes) {
        uint at = 2*(group*tiles+i);
        candidate = best(candidate, long2(partial[at],partial[at+1]));
    }
    threadgroup long2 terms[lanes];
    long2 selected = select_group(candidate, terms, lane);
    if (lane == 0) { output[2*group] = selected.x; output[2*group+1] = selected.y; }
}
