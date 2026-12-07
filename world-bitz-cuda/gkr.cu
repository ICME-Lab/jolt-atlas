#include "vendor/flock/lookahead.cuh"
#include "vendor/requant/finish_round.cuh"

#include <algorithm>
#include <memory>
#include <new>

namespace bitz_cuda {

struct GkrPlan {
    cudaGraphExec_t graph = nullptr;
    uint32_t* nibbles = nullptr;
    F128 *tables = nullptr, *products = nullptr, *arena = nullptr, *low = nullptr, *high = nullptr;
    WidePair *partial = nullptr, *reduce_a = nullptr, *reduce_b = nullptr;

    RoundPair *ahead = nullptr, *ahead_a = nullptr, *ahead_b = nullptr;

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

__global__ void reset(GkrState* state, const GkrState* prefix, unsigned columns) {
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
    for (unsigned i = seed; i < rounds; ++i) {
        eq_extend<<<grid(pow2(i)), threads, 0, stream>>>(point, table, start, i);
    }
}

void make_output_eq(cudaStream_t stream, const F128* point, F128* table, unsigned rounds) {
    const unsigned seed = std::min(rounds, 8u);
    eq_output_seed<<<1, threads, 0, stream>>>(point, table, seed);
    for (unsigned i = seed; i < rounds; ++i) {
        eq_output_extend<<<grid(pow2(i)), threads, 0, stream>>>(point, table, i);
    }
}

void finish(cudaStream_t stream, const GkrPlan& p, Index count, GkrState* state,
            F128* out, unsigned axis) {
    const WidePair* input = p.partial;
    WidePair* scratch = p.reduce_a;
    while (count > tile_limit) {
        Index next = ceil_div(count, tile_limit);
        reduce<<<unsigned(next), threads, 0, stream>>>(input, count, scratch);
        input = scratch;
        scratch = scratch == p.reduce_a ? p.reduce_b : p.reduce_a;
        count = next;
    }
    finish_round<<<1, threads, 0, stream>>>(input, count, state, out, axis);
}

template<unsigned Pending>
void dense_two(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right,
               unsigned split, unsigned axis, GkrState* state, F128* out) {
    const unsigned next = axis - 1;
    Index count = pow2(next - std::min(next, split));
    lookahead<Pending><<<unsigned(count), threads, 0, stream>>>(
        left, right, p.low, p.high, split, axis, state, p.ahead);
    const RoundPair* input = p.ahead;
    RoundPair* scratch = p.ahead_a;
    while (count > tile_limit) {
        const Index blocks = ceil_div(count, tile_limit);
        reduce_lookahead<<<dim3(unsigned(blocks), 4), threads, 0, stream>>>(
            input, count, scratch);
        input = scratch;
        scratch = scratch == p.ahead_a ? p.ahead_b : p.ahead_a;
        count = blocks;
    }
    finish_lookahead<<<1, threads, 0, stream>>>(input, count, state, out, axis);
}

template<unsigned Depth>
void first_compressed(cudaStream_t stream, const GkrPlan& p, Index groups, unsigned s,
                      unsigned split, unsigned axis, GkrState* state, F128* out) {
    const Index count = pow2(axis - split);
    compressed_message<Depth><<<unsigned(count), threads, 0, stream>>>(
        p.nibbles, p.tables, p.products, groups, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis);
}

template<unsigned Depth>
void dense(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right, unsigned s,
           unsigned split, unsigned axis, GkrState* state, F128* out) {
    const Index count = pow2(axis - std::min(axis, split));
    message<Depth><<<unsigned(count), threads, 0, stream>>>(
        left, right, p.nibbles, p.tables, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis);
}

template<unsigned Depth>
void bind_compressed(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right, unsigned s,
                     unsigned axis, const GkrState* state) {
    compressed_bind<Depth><<<grid(pow2(axis)), threads, 0, stream>>>(
        p.nibbles, p.tables, s, axis, state, left, right);
}

void enqueue(cudaStream_t stream, const GkrPlan& p, unsigned t, unsigned s, unsigned tail_pairs,
             unsigned lookahead_pairs, const Index* offset, Inputs in, Outputs out) {
    const Index rows = pow2(t), columns = pow2(s), count = rows * columns, groups = rows / 4;
    reset<<<1, 32, 0, stream>>>(out.state, in.prefix, s);
    const auto tiles = ceil_div(groups, transpose_rows) * (columns / transpose_columns);
    pack_tree<<<unsigned(tiles), threads, 0, stream>>>(in.bits, p.nibbles, rows, columns);
    make_tables<<<grid(groups), threads, 0, stream>>>(in.row_images, p.tables, groups);
    make_products<<<grid(groups * 16), threads, 0, stream>>>(p.tables, p.products, groups);
    if (t > 3) {
        start_upper<<<grid(count / 8), threads, 0, stream>>>(
            p.nibbles, p.tables, p.arena + offset[3], s, count / 8);
        for (unsigned depth = 4; depth < t; ++depth) {
            const Index length = count >> depth;
            product_layer<<<grid(length), threads, 0, stream>>>(
                p.arena + offset[depth - 1], p.arena + offset[depth], length);
        }
    }
    // The verifier obtains its initial root evaluation from the column sums.
    // The World prover drops the roots from grand_product, so stop one layer earlier.
    F128* proof = out.messages;
    for (int depth = int(t) - 1; depth >= 0; --depth) {
        const unsigned axes = s + t - unsigned(depth) - 1;
        const unsigned top = axes - 1;
        const unsigned split = std::min({s, 12u, top});
        make_eq(stream, out.state->point, p.low, 0, split);
        make_eq(stream, out.state->point, p.high, split, top - split);

        F128* left = depth < 3 ? p.arena : p.arena + offset[depth];
        F128* right = left + pow2(depth < 3 ? top : axes);
        unsigned axis = top;
        unsigned pending = 0;
        if (depth < 3) {
            if (depth == 0) first_compressed<0>(stream, p, groups, s, split, axis, out.state, proof);
            if (depth == 1) first_compressed<1>(stream, p, groups, s, split, axis, out.state, proof);
            if (depth == 2) first_compressed<2>(stream, p, groups, s, split, axis, out.state, proof);
            --axis;
            if (pow2(axis) > tail_pairs) {
                if (depth == 0) dense<0>(stream, p, left, right, s, split, axis, out.state, proof + 2);
                if (depth == 1) dense<1>(stream, p, left, right, s, split, axis, out.state, proof + 2);
                if (depth == 2) dense<2>(stream, p, left, right, s, split, axis, out.state, proof + 2);
                --axis;
                pending = 1;
            } else {
                if (depth == 0) bind_compressed<0>(stream, p, left, right, s, top, out.state);
                if (depth == 1) bind_compressed<1>(stream, p, left, right, s, top, out.state);
                if (depth == 2) bind_compressed<2>(stream, p, left, right, s, top, out.state);
            }
        } else if (pow2(axis) > tail_pairs) {
            dense<3>(stream, p, left, right, s, split, axis, out.state, proof);
            --axis;
            pending = 1;
        }
        while (pending && lookahead_pairs && axis >= 2 &&
               pow2(axis - 1) > tail_pairs && pow2(axis - 1) >= lookahead_pairs) {
            F128* record = proof + 2 * (top - axis);
            if (pending == 1)
                dense_two<1>(stream, p, left, right, split, axis, out.state, record);
            else
                dense_two<2>(stream, p, left, right, split, axis, out.state, record);
            axis -= 2;
            pending = 2;
        }
        while (pow2(axis) > tail_pairs) {
            F128* record = proof + 2 * (top - axis);
            if (pending == 2) dense<5>(stream, p, left, right, s, split, axis, out.state, record);
            else dense<4>(stream, p, left, right, s, split, axis, out.state, record);
            --axis;
            pending = 1;
        }
        layer_tail<<<1, threads, 0, stream>>>(left, right, p.low, p.high, split, axes, axis,
                                             pending, out.state, proof + 2 * (top - axis));
        proof += 2 * (axes + 1);
    }
    make_output_eq(stream, out.state->point + s, out.row_weights, t);
    finish_factors<<<grid(rows), threads, 0, stream>>>(
        in.row_images, out.row_weights, rows, out.row_weights, out.state, out.target);
    make_output_eq(stream, out.state->point, out.column_weights, s);
}

} // namespace

Index message_count(unsigned t, unsigned s) {
    return 2 * Index(t) * (Index(s) + 1) + Index(t) * (t ? t - 1 : 0);
}

cudaError_t make_plan(GkrPlan** result, unsigned t, unsigned s, Inputs in, Outputs out,
                      unsigned tail_pairs, unsigned lookahead_pairs) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (t < 7 || s < 7 || t > 28 || s > 28 || t + s < 20 || t + s > 35 || !tail_pairs ||
        !in.bits || !in.row_images || !in.prefix || !out.state || in.prefix == out.state ||
        !out.messages || !out.row_weights || !out.column_weights || !out.target)
        return cudaErrorInvalidValue;

    const Index rows = pow2(t), count = pow2(t + s);
    Index offset[35]{}, upper = 0;
    for (unsigned depth = 3; depth < t; ++depth) {
        offset[depth] = upper;
        upper += count >> depth;
    }
    const unsigned max_axis = t + s - 2, split = std::min(s, 12u);
    const Index partial_count = pow2(max_axis - split);

    std::unique_ptr<GkrPlan> p(new (std::nothrow) GkrPlan);
    if (!p) return cudaErrorMemoryAllocation;
    // Upper layers together occupy less than the largest bound-child buffer.
    // All of them have been consumed by the time the compressed layers bind.
    cudaError_t err;
    if ((err = allocate(&p->nibbles, count / 32)) != cudaSuccess ||
        (err = allocate(&p->tables, rows * 4)) != cudaSuccess ||
        (err = allocate(&p->products, rows * 8)) != cudaSuccess ||
        (err = allocate(&p->arena, std::max(upper, count / 2))) != cudaSuccess ||
        (err = allocate(&p->low, pow2(split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->high, pow2(max_axis - split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->partial, partial_count)) != cudaSuccess ||
        (err = allocate(&p->reduce_a, ceil_div(partial_count, tile_limit))) != cudaSuccess ||
        (err = allocate(&p->reduce_b, ceil_div(partial_count, tile_limit))) != cudaSuccess)
        return err;

    if (lookahead_pairs && pow2(max_axis - 3) >= lookahead_pairs &&
        pow2(max_axis - 3) > tail_pairs) {
        const unsigned axis = max_axis - 3; // the earliest second message after the leaf LUT
        const Index blocks = pow2(axis - std::min(axis, split));
        const Index reduced = ceil_div(blocks, tile_limit);
        if ((err = allocate(&p->ahead, blocks)) != cudaSuccess ||
            (err = allocate(&p->ahead_a, reduced)) != cudaSuccess ||
            (err = allocate(&p->ahead_b, reduced)) != cudaSuccess)
            return err;
    }

    cudaStream_t stream;
    err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) return err;
    cudaGraph_t graph = nullptr;
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err == cudaSuccess) {
        enqueue(stream, *p, t, s, tail_pairs, lookahead_pairs, offset, in, out);
        const auto launch_error = cudaGetLastError();
        err = cudaStreamEndCapture(stream, &graph);
        if (launch_error != cudaSuccess) err = launch_error;
        if (err == cudaSuccess) err = cudaGraphInstantiate(&p->graph, graph, 0);
    }
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    if (err == cudaSuccess) *result = p.release();
    return err;
}

cudaError_t launch(const GkrPlan* p, cudaStream_t stream) {
    return p ? cudaGraphLaunch(p->graph, stream) : cudaErrorInvalidValue;
}

void destroy(GkrPlan* p) { delete p; }

} // namespace bitz_cuda
