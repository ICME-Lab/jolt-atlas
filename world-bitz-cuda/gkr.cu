#include "vendor/flock/lookahead.cuh"


#include <algorithm>
#include <memory>
#include <new>

namespace bitz_cuda {

struct GkrPlan {
    cudaGraphExec_t graph = nullptr;
    uint32_t* nibbles = nullptr;
    F128 *tables = nullptr, *products = nullptr, *arena = nullptr, *low = nullptr, *high = nullptr;
    FieldPair *partial = nullptr, *reduce_a = nullptr, *reduce_b = nullptr;

    FieldPair *ahead = nullptr, *ahead_a = nullptr, *ahead_b = nullptr;

    unsigned row_log, col_log, tail_pairs, lookahead_pairs, lookahead_blocks = 1, steps = 0;
    GkrVariant variant = GkrVariant::baseline;

    ~GkrPlan() {
        if (graph) cudaGraphExecDestroy(graph);
        if (nibbles) cudaFree(nibbles);
        if (tables) cudaFree(tables);
        if (products) cudaFree(products);
        if (arena) cudaFree(arena);
        if (low) cudaFree(low);
        if (high) cudaFree(high);
        if (partial) cudaFree(partial);
        if (reduce_a) cudaFree(reduce_a);
        if (reduce_b) cudaFree(reduce_b);
        if (ahead) cudaFree(ahead);
        if (ahead_a) cudaFree(ahead_a);
        if (ahead_b) cudaFree(ahead_b);
    }
};

namespace {

constexpr Index pow2(unsigned n) { return Index(1) << n; }
constexpr Index ceil_div(Index n, Index d) { return (n + d - 1) / d; }
constexpr unsigned grid(Index work) { return unsigned(ceil_div(work, threads)); }

__global__ void build_prefix(GkrState* prefix, const uint8_t* bytes, Index size,
                             unsigned columns) {
    ShakeLane shake;
    shake.lane = threadIdx.x;
    shake.absorbing = shake.reader = 0;
    shake.read = shake.offset = 0;
    for (Index base = 0; base < size;) {
        const Index remaining = size - base;
        const unsigned start = 8 * shake.lane;
        if (start < 168) {
            u64 word = 0;
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                if (start + i < remaining) word |= u64(bytes[base + start + i]) << (8 * i);
            shake.absorbing ^= word;
        }
        if (remaining >= 168) shake.absorbing = keccak(shake.absorbing, shake.lane);
        else shake.offset = unsigned(remaining);
        base += remaining >= 168 ? 168 : remaining;
    }
    for (unsigned i = 0; i < columns; ++i) {
        const F128 r = shake.sample();
        if (!threadIdx.x) prefix->point[i] = r;
    }
    shake.save(prefix->shake);
}

__global__ void reset(GkrState* state, const GkrState* prefix, unsigned columns, GkrTiming* timing) {
    const unsigned lane = threadIdx.x;
    if (lane < 25) {
        state->shake.absorbing[lane] = prefix->shake.absorbing[lane];
        state->shake.reader[lane] = prefix->shake.reader[lane];
    }
    if (lane < columns) state->point[lane] = prefix->point[lane];
    if (!lane) {
        state->shake.offset = prefix->shake.offset;
        state->shake.read = prefix->shake.read;
        state->equality = {1, 0};
        if (timing) *timing = {};
    }
}

template<typename T>
cudaError_t allocate(T** ptr, Index n) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), n * sizeof(T));
}

void make_eq(cudaStream_t stream, const F128* point, F128* table, unsigned start,
             unsigned rounds) {
    const unsigned seed = std::min(rounds, 8u);
    eq_seed<<<1, threads, 0, stream>>>(point, table, start, seed);
    for (unsigned i = seed; i < rounds; i += 2) {
        eq_extend<<<grid(pow2(i)), threads, 0, stream>>>(point, table, start, i, i + 1 < rounds);
    }
}

void make_output_eq(cudaStream_t stream, const F128* point, F128* table, unsigned rounds,
                    const F128* images = nullptr, const GkrState* state = nullptr,
                    F128* target = nullptr) {
    const unsigned seed = std::min(rounds, 8u);
    eq_output_seed<<<1, threads, 0, stream>>>(point, table, seed,
        seed == rounds ? images : nullptr, state, target);
    for (unsigned i = seed; i < rounds; i += 2) {
        eq_output_extend<<<grid(pow2(i)), threads, 0, stream>>>(point, table, i,
            i + 1 < rounds, i + 2 >= rounds ? images : nullptr);
    }
}

void finish(cudaStream_t stream, const GkrPlan& p, Index count, GkrState* state,
            F128* out, unsigned axis, GkrTiming* timing) {
    const FieldPair* input = p.partial;
    FieldPair* scratch = p.reduce_a;
    while (count > reduce_tile) {
        Index next = ceil_div(count, reduce_tile);
        reduce<<<unsigned(next), threads, 0, stream>>>(input, count, scratch);
        input = scratch;
        scratch = scratch == p.reduce_a ? p.reduce_b : p.reduce_a;
        count = next;
    }
    finish_round<<<1, threads, 0, stream>>>(input, count, state, out, axis, timing);
}

template<unsigned Pending>
void dense_two(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right,
               unsigned split, unsigned axis, GkrState* state, F128* out, GkrTiming* timing) {
    const unsigned next = axis - 1;
    Index count = pow2(next - std::min({next, split, 8u}));
    lookahead<Pending><<<unsigned(count), threads, 0, stream>>>(
        left, right, p.low, p.high, split, axis, state, p.ahead);
    const FieldPair* input = p.ahead;
    FieldPair* scratch = p.ahead_a;
    while (count > reduce_tile) {
        const Index blocks = ceil_div(count, reduce_tile);
        reduce_lookahead<<<dim3(unsigned(blocks), 4), threads, 0, stream>>>(
            input, count, scratch);
        input = scratch;
        scratch = scratch == p.ahead_a ? p.ahead_b : p.ahead_a;
        count = blocks;
    }
    finish_lookahead<<<1, threads, 0, stream>>>(input, count, state, out, axis, timing);
}

template<unsigned Depth>
void first_compressed(cudaStream_t stream, const GkrPlan& p, Index groups, const uint32_t* packed, unsigned s,
                      unsigned split, unsigned axis, GkrState* state, F128* out, GkrTiming* timing) {
    const Index count = pow2(axis - split);
    if constexpr (Depth < 2) {
        if (p.variant == GkrVariant::paired_short_columns && split == 7 && count >= 2) {
            compressed_message<Depth, threads / 2><<<unsigned(count / 2), threads, 0, stream>>>(
                packed, p.tables, p.products, groups, s, p.low, p.high, split, axis, state, p.partial);
            finish(stream, p, count / 2, state, out, axis, timing);
            return;
        }
    }
    compressed_message<Depth><<<unsigned(count), threads, 0, stream>>>(
        packed, p.tables, p.products, groups, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis, timing);
}

template<unsigned Depth, LeafMode Mode = LeafMode::store>
void dense(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right, const uint32_t* packed, unsigned s,
           unsigned split, unsigned axis, GkrState* state, F128* out, GkrTiming* timing) {
    const Index count = pow2(axis - std::min({axis, split, 8u}));
    message<Depth, Mode><<<unsigned(count), threads, 0, stream>>>(
        left, right, packed, p.tables, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis, timing);
}

void enqueue_pack(cudaStream_t stream, const uint32_t* bits, uint32_t* packed,
                  Index rows, Index columns) {
    const Index tiles = ceil_div(rows / 4, transpose_rows) * (columns / transpose_columns);
    pack_tree<<<unsigned(tiles), threads, 0, stream>>>(bits, packed, rows, columns);
}

bool fits_tail(unsigned axis, unsigned split, unsigned pairs, unsigned pending) {
    const Index count = pow2(axis);
    const Index groups = pow2(axis - std::min(axis, split));
    return count <= pairs && groups <= 2 &&
           (pending < 2 || count <= threads);
}

unsigned enqueue(cudaStream_t stream, const GkrPlan& p, unsigned t, unsigned s, unsigned tail_pairs,
             unsigned lookahead_pairs, const Index* offset, Inputs in, Outputs out) {
    const Index rows = pow2(t), columns = pow2(s), count = rows * columns, groups = rows / 4;
    const uint32_t* packed = in.packed ? in.packed : p.nibbles;
    reset<<<1, 32, 0, stream>>>(out.state, in.prefix, s, out.timing);
    if (!in.packed) enqueue_pack(stream, in.bits, p.nibbles, rows, columns);
    make_tables<<<grid(groups), threads, 0, stream>>>(in.row_images, p.tables, groups);
    make_products<<<grid(groups * 16), threads, 0, stream>>>(p.tables, p.products, groups);
    start_upper<<<grid(count / 8), threads, 0, stream>>>(
        packed, p.tables, p.arena + offset[3], s, count / 8);
    for (unsigned depth = 4; depth < t; depth += 2) {
        if (depth + 1 < t) {
            const Index length = count >> (depth + 1);
            product_two_layers<<<grid(length), threads, 0, stream>>>(
                p.arena + offset[depth - 1], p.arena + offset[depth],
                p.arena + offset[depth + 1], length);
        } else {
            const Index length = count >> depth;
            product_layer<<<grid(length), threads, 0, stream>>>(
                p.arena + offset[depth - 1], p.arena + offset[depth], length);
        }
    }
    // The verifier obtains its initial root evaluation from the column sums.
    // The World prover drops the roots from grand_product, so stop one layer earlier.
    F128* proof = out.messages;
    const unsigned tail_limit = std::min(tail_pairs, threads * 4u);
    unsigned steps = 0;
    for (int depth = int(t) - 1; depth >= 0; --depth) {
        const unsigned axes = s + t - unsigned(depth) - 1;
        const unsigned top = axes - 1;
        const unsigned split = std::min({s, 12u, top});
        make_eq(stream, out.state->point, p.low, 0, split);
        if (top > split) make_eq(stream, out.state->point, p.high, split, top - split);

        const bool delayed_leaf = depth == 0 && p.variant == GkrVariant::delayed_leaf;
        F128* left = depth < 3 ? p.arena : p.arena + offset[depth];
        F128* right = left + pow2(depth < 3 ? top - unsigned(delayed_leaf) : axes);
        unsigned axis = top;
        unsigned pending = 0;
        if (depth < 3) {
            if (depth == 0) first_compressed<0>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            if (depth == 1) first_compressed<1>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            if (depth == 2) first_compressed<2>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            --axis;
            if (delayed_leaf) {
                // Emit round two before reading its challenge. Round three
                // recomputes the first fold from the packed leaves.
                dense<0, LeafMode::omit_store>(
                    stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                --axis;
                dense<0, LeafMode::recompute>(
                    stream, p, left, right, packed, s, split, axis, out.state, proof + 4, out.timing);
                --axis;
                pending = 1;
            } else if (!fits_tail(axis, split, tail_limit, 1)) {
                if (depth == 0) dense<0>(stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                if (depth == 1) dense<1>(stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                if (depth == 2) dense<2>(stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                --axis;
                pending = 1;
            } else {
                F128* record = proof + 2;
                if (depth == 0) layer_tail<0><<<1, threads, 0, stream>>>(
                    left, right, p.low, p.high, split, axes, axis, 1, packed, p.tables, s, out.state, record, out.timing);
                if (depth == 1) layer_tail<1><<<1, threads, 0, stream>>>(
                    left, right, p.low, p.high, split, axes, axis, 1, packed, p.tables, s, out.state, record, out.timing);
                if (depth == 2) layer_tail<2><<<1, threads, 0, stream>>>(
                    left, right, p.low, p.high, split, axes, axis, 1, packed, p.tables, s, out.state, record, out.timing);
                proof += 2 * (axes + 1);
                continue;
            }
        } else if (!fits_tail(axis, split, tail_limit, 0)) {
            dense<3>(stream, p, left, right, packed, s, split, axis, out.state, proof, out.timing);
            --axis;
            pending = 1;
        }
        while (pending && p.ahead && axis >= 2 &&
               pow2(axis - 1) > tail_limit && pow2(axis - 1) >= lookahead_pairs &&
               pow2(axis - 1 - std::min({axis - 1, split, 8u})) >= p.lookahead_blocks) {
            F128* record = proof + 2 * (top - axis);
            if (pending == 1)
                dense_two<1>(stream, p, left, right, split, axis, out.state, record, out.timing);
            else
                dense_two<2>(stream, p, left, right, split, axis, out.state, record, out.timing);
            axis -= 2;
            pending = 2;
            ++steps;
        }
        while (!fits_tail(axis, split, tail_limit, pending)) {
            F128* record = proof + 2 * (top - axis);
            if (pending == 2) dense<5>(stream, p, left, right, packed, s, split, axis, out.state, record, out.timing);
            else dense<4>(stream, p, left, right, packed, s, split, axis, out.state, record, out.timing);
            --axis;
            pending = 1;
        }
        layer_tail<><<<1, threads, 0, stream>>>(left, right, p.low, p.high, split, axes, axis,
                                             pending, nullptr, nullptr, s, out.state, proof + 2 * (top - axis), out.timing);
        proof += 2 * (axes + 1);
    }
    make_output_eq(stream, out.state->point + s, out.row_weights, t,
                   in.row_images, out.state, out.target);
    make_output_eq(stream, out.state->point, out.column_weights, s);
    return steps;
}

} // namespace

Index message_count(unsigned t, unsigned s) {
    return 2 * Index(t) * (Index(s) + 1) + Index(t) * (t ? t - 1 : 0);
}

namespace {

bool valid_shape(unsigned t, unsigned s) {
    return t >= 7 && s >= 7 && t <= 28 && s <= 28 && t + s >= 20 && t + s <= 35;
}

struct Range {
    const void* ptr;
    Index bytes;
};

bool overlaps(Range a, Range b) {
    const auto first = reinterpret_cast<uintptr_t>(a.ptr), second = reinterpret_cast<uintptr_t>(b.ptr);
    return first <= second ? second - first < a.bytes : first - second < b.bytes;
}

bool disjoint(unsigned t, unsigned s, Inputs in, Outputs out) {
    const Range ranges[] = {
        {in.packed ? in.packed : in.bits, pow2(t + s) / 8},
        {in.row_images, pow2(t) * sizeof(F128)}, {in.prefix, sizeof(GkrState)},
        {out.state, sizeof(GkrState)}, {out.messages, message_count(t, s) * sizeof(F128)},
        {out.row_weights, pow2(t) * sizeof(F128)}, {out.column_weights, pow2(s) * sizeof(F128)},
        {out.target, sizeof(F128)}, {out.timing, sizeof(GkrTiming)},
    };
    for (unsigned i = 0; i < sizeof(ranges) / sizeof(*ranges); ++i) {
        if (!ranges[i].ptr) {
            if (i + 1 == sizeof(ranges) / sizeof(*ranges)) continue;
            return false;
        }
        for (unsigned j = 0; j < i; ++j) {
            if (overlaps(ranges[i], ranges[j])) return false;
        }
    }
    return true;
}

cudaError_t capture(GkrPlan& p, Inputs in, Outputs out) {
    cudaStream_t stream;
    auto err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) return err;
    const unsigned t = p.row_log, s = p.col_log;
    Index offset[35]{}, upper = 0;
    for (unsigned depth = 3; depth < t; ++depth) {
        offset[depth] = upper;
        upper += pow2(t + s - depth);
    }
    cudaGraph_t graph = nullptr;
    unsigned steps = 0;
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err == cudaSuccess) {
        steps = enqueue(stream, p, t, s, p.tail_pairs, p.lookahead_pairs, offset, in, out);
        const auto launch_error = cudaGetLastError();
        err = cudaStreamEndCapture(stream, &graph);
        if (launch_error != cudaSuccess) err = launch_error;
    }
    bool instantiate = !p.graph;
    if (err == cudaSuccess && p.graph) {
        cudaGraphExecUpdateResultInfo info{};
        err = cudaGraphExecUpdate(p.graph, graph, &info);
        if (err == cudaErrorGraphExecUpdateFailure) {
            cudaGetLastError();
            err = cudaSuccess;
            instantiate = true;
        }
    }
    if (err == cudaSuccess && instantiate) {
        cudaGraphExec_t updated = nullptr;
        err = cudaGraphInstantiate(&updated, graph, 0);
        if (err == cudaSuccess) {
            if (p.graph) cudaGraphExecDestroy(p.graph);
            p.graph = updated;
        }
    }
    if (err == cudaSuccess) p.steps = steps;
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    return err;
}

} // namespace

cudaError_t prepare_prefix(GkrState* prefix, const uint8_t* bytes, uint64_t count,
                           unsigned columns, cudaStream_t stream) {
    if (!prefix || (count && !bytes) ||
        columns < 7 || columns > 28 ||
        (count && overlaps({prefix, sizeof(GkrState)}, {bytes, count})))
        return cudaErrorInvalidValue;
    build_prefix<<<1, 32, 0, stream>>>(prefix, bytes, count, columns);
    return cudaGetLastError();
}

cudaError_t pack(unsigned t, unsigned s, const uint32_t* bits, uint32_t* packed, cudaStream_t stream) {
    if (!valid_shape(t, s) || !bits || !packed) return cudaErrorInvalidValue;
    const Index bytes = pow2(t + s) / 8;
    if (overlaps({bits, bytes}, {packed, bytes})) return cudaErrorInvalidValue;
    enqueue_pack(stream, bits, packed, pow2(t), pow2(s));
    return cudaGetLastError();
}

cudaError_t rebind(GkrPlan* p, Inputs in, Outputs out) {
    if (!p || !disjoint(p->row_log, p->col_log, in, out)) return cudaErrorInvalidValue;
    if (!in.packed && !p->nibbles) {
        const auto err = allocate(&p->nibbles, pow2(p->row_log + p->col_log) / 32);
        if (err != cudaSuccess) return err;
    }
    return capture(*p, in, out);
}

cudaError_t make_plan(GkrPlan** result, unsigned t, unsigned s, Inputs in, Outputs out,
                      unsigned tail_pairs, unsigned lookahead_pairs, GkrVariant variant) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (variant == GkrVariant::automatic)
        variant = lookahead_pairs ? GkrVariant::baseline : GkrVariant::delayed_leaf;
    if (!valid_shape(t, s) || !tail_pairs || !disjoint(t, s, in, out) ||
        (variant == GkrVariant::delayed_leaf && lookahead_pairs))
        return cudaErrorInvalidValue;

    const Index rows = pow2(t), count = pow2(t + s);
    const unsigned max_axis = t + s - 2, split = std::min(s, 12u);
    const Index partial_count = std::max(pow2(max_axis - split),
        pow2(max_axis - 1 - std::min(split, 8u)));
    const Index reduced_count = ceil_div(partial_count, reduce_tile);

    std::unique_ptr<GkrPlan> p(new (std::nothrow) GkrPlan);
    if (!p) return cudaErrorMemoryAllocation;
    p->row_log = t;
    p->col_log = s;
    p->tail_pairs = tail_pairs;
    p->lookahead_pairs = lookahead_pairs;
    p->variant = variant;
    cudaError_t err;
    if ((!in.packed && (err = allocate(&p->nibbles, count / 32)) != cudaSuccess) ||
        (err = allocate(&p->tables, rows * 4)) != cudaSuccess ||
        (err = allocate(&p->products, rows * 8)) != cudaSuccess ||
        (err = allocate(&p->arena, count / (variant == GkrVariant::delayed_leaf ? 4 : 2))) != cudaSuccess ||
        (err = allocate(&p->low, pow2(split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->high, pow2(max_axis - split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->partial, partial_count)) != cudaSuccess ||
        (err = allocate(&p->reduce_a, reduced_count)) != cudaSuccess ||
        (err = allocate(&p->reduce_b, reduced_count)) != cudaSuccess)
        return err;

    if (lookahead_pairs) {
        int device, sms;
        if ((err = cudaGetDevice(&device)) != cudaSuccess ||
            (err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
            return err;
        p->lookahead_blocks = unsigned(sms);
        const unsigned axis = max_axis - 3;
        const Index blocks = pow2(axis - std::min({axis, split, 8u}));
        if (pow2(axis) >= lookahead_pairs && pow2(axis) > std::min(tail_pairs, threads * 4u) &&
            blocks >= p->lookahead_blocks) {
            const Index reduced = ceil_div(blocks, reduce_tile);
            if ((err = allocate(&p->ahead, 4 * blocks)) != cudaSuccess ||
                (err = allocate(&p->ahead_a, 4 * reduced)) != cudaSuccess ||
                (err = allocate(&p->ahead_b, 4 * reduced)) != cudaSuccess)
                return err;
        }
    }

    err = capture(*p, in, out);
    if (err == cudaSuccess) *result = p.release();
    return err;
}

cudaError_t launch(const GkrPlan* p, cudaStream_t stream) {
    return p ? cudaGraphLaunch(p->graph, stream) : cudaErrorInvalidValue;
}

void destroy(GkrPlan* p) { delete p; }

unsigned lookahead_steps(const GkrPlan* p) { return p ? p->steps : 0; }

} // namespace bitz_cuda
