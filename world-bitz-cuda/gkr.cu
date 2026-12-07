#include "kernels.cuh"
#include "columns.cuh"
#include "ring.cuh"

#include <algorithm>
#include <memory>
#include <new>

namespace bitz_cuda {

struct GkrPlan {
    cudaGraphExec_t graph = nullptr;
    uint32_t* nibbles = nullptr;
    F128 *tables = nullptr, *products = nullptr, *arena = nullptr, *low = nullptr, *high = nullptr;
    BlakeCv* column_hash = nullptr;
    FieldPair *partial = nullptr, *reduce_a = nullptr, *reduce_b = nullptr;

    unsigned row_log, col_log, tail_pairs;
    const uint32_t* ring_bits_input = nullptr;
    const RingState* ring_state = nullptr;

    ~GkrPlan() {
        if (graph) cudaGraphExecDestroy(graph);
        if (nibbles) cudaFree(nibbles);
        if (tables) cudaFree(tables);
        if (products) cudaFree(products);
        if (arena) cudaFree(arena);
        if (column_hash) cudaFree(column_hash);
        if (low) cudaFree(low);
        if (high) cudaFree(high);
        if (partial) cudaFree(partial);
        if (reduce_a) cudaFree(reduce_a);
        if (reduce_b) cudaFree(reduce_b);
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
    shake.absorb_bytes(bytes, size);
    for (unsigned i = 0; i < columns; ++i) {
        const F128 r = shake.sample();
        if (!threadIdx.x) prefix->point[i] = r;
    }
    shake.save(prefix->shake);
}

__global__ void init_transcript(ShakeState* state, const uint8_t* bytes, Index size) {
    ShakeLane shake;
    shake.lane = threadIdx.x;
    shake.absorbing = shake.reader = 0;
    shake.read = shake.offset = 0;
    shake.absorb_bytes(bytes, size);
    shake.save(*state);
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
        if (timing) {
            timing->shake_ns = 0;
            timing->finish_reduce_ns = 0;
            timing->tail_arithmetic_ns = 0;
        }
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

const FieldPair* reduce_partials(cudaStream_t stream, const GkrPlan& p, Index& count) {
    const FieldPair* input = p.partial;
    FieldPair* scratch = p.reduce_a;
    while (count > reduce_tile) {
        Index next = ceil_div(count, reduce_tile);
        reduce<<<unsigned(next), threads, 0, stream>>>(input, count, scratch);
        input = scratch;
        scratch = scratch == p.reduce_a ? p.reduce_b : p.reduce_a;
        count = next;
    }
    return input;
}

void finish(cudaStream_t stream, const GkrPlan& p, Index count, GkrState* state,
            F128* out, unsigned axis, GkrTiming* timing) {
    const auto* input = reduce_partials(stream, p, count);
    finish_round<<<1, threads, 0, stream>>>(input, count, state, out, axis, timing);
}

template<unsigned Depth>
void first_compressed(cudaStream_t stream, const GkrPlan& p, Index groups, const uint32_t* packed, unsigned s,
                      unsigned split, unsigned axis, GkrState* state, F128* out, GkrTiming* timing) {
    const Index count = pow2(axis - split);
    compressed_message<Depth><<<unsigned(count), threads, 0, stream>>>(
        packed, p.tables, p.products, groups, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis, timing);
}

template<unsigned Depth, LeafMode Mode = LeafMode::store>
void dense(cudaStream_t stream, const GkrPlan& p, F128* left, F128* right, const uint32_t* packed, unsigned s,
           unsigned split, unsigned axis, GkrState* state, F128* out, GkrTiming* timing) {
    constexpr unsigned log_tile = dense_tile<Depth> == threads ? 8 : 10;
    const Index count = pow2(axis - std::min({axis, split, log_tile}));
    const F128* tables = p.tables;
#if BITZ_GKR_VARIANT & 1
    if constexpr (Depth < 3) {
        const Index groups = pow2(p.row_log) / 4;
        F128* folded;
        if constexpr (Depth == 0) {
            // The leaf's first round has finished. No later layer reads products.
            folded = p.products;
        } else if constexpr (Depth == 1) {
            // The first half still holds the products needed by the leaf.
            folded = p.products + groups * 16;
        } else {
            // This layer writes its folded children in the first eighth.
            folded = p.arena + pow2(p.row_log + p.col_log) / 8;
        }
        const Index entries = groups * (Depth == 0 ? 8 : 16);
        make_fold_tables<Depth, Mode == LeafMode::recompute><<<grid(entries), threads, 0, stream>>>(
            p.tables, folded, groups, axis, state);
        tables = folded;
    }
#endif
    message<Depth, Mode><<<unsigned(count), threads, 0, stream>>>(
        left, right, packed, tables, s, p.low, p.high, split, axis, state, p.partial);
    finish(stream, p, count, state, out, axis, timing);
}

void enqueue_pack(cudaStream_t stream, const uint32_t* bits, uint32_t* packed,
                  Index rows, Index columns) {
    const Index tiles = ceil_div(rows / 4, transpose_rows) * (columns / transpose_columns);
    pack_tree<<<unsigned(tiles), threads, 0, stream>>>(bits, packed, rows, columns);
}

bool fits_tail(unsigned axis, unsigned split, unsigned pairs) {
    const Index count = pow2(axis);
    const Index groups = pow2(axis - std::min(axis, split));
    return count <= pairs && groups <= 2;
}

void enqueue_columns(cudaStream_t stream, const GkrPlan& p, const Inputs& in) {
    static_assert(threads == 32 * column_warps);
    const auto& fold = in.columns;
    const Index rows = pow2(p.row_log), columns = pow2(p.col_log), words = rows / 32;
    const unsigned tile_words = unsigned(std::min(words, Index(column_words_per_tile)));
    const unsigned warps = std::max(1u, tile_words / 32);
    const unsigned tiles_per_block = column_warps / warps;
    const Index tiles = words / tile_words;
    // The GKR tree overwrites the arena after the column reduction is complete.
    auto* partials = tiles == 1 ? fold.sums : reinterpret_cast<Integer128*>(p.arena);
    column_tiles<<<unsigned(ceil_div(columns * tiles, tiles_per_block)), threads, 0, stream>>>(
        in.bits, fold.row_exponents, partials, words, tile_words, warps, tiles, columns * tiles);
    if (tiles > 1) {
        column_totals<<<unsigned(ceil_div(columns, column_warps)), threads, 0, stream>>>(
            partials, fold.sums, tiles, columns);
    }
}

__global__ void mark_tree_ready(GkrTiming* timing) {
    timing->tree_ready_ns = diagnostic_stamp(true);
}

cudaError_t enqueue(cudaStream_t stream, cudaStream_t hash_stream, cudaEvent_t fork, cudaEvent_t join,
                    const GkrPlan& p, unsigned t, unsigned s, const Index* offset,
                    Inputs in, Outputs out) {
    const Index rows = pow2(t), columns = pow2(s), count = rows * columns, groups = rows / 4;
    const auto fold = in.columns;
    if (fold.sums) {
        enqueue_columns(stream, p, in);
        auto err = cudaEventRecord(fork, stream);
        if (err != cudaSuccess) return err;
        if ((err = cudaStreamWaitEvent(hash_stream, fork, 0)) != cudaSuccess) return err;
        Index count = columns / column_records_per_chunk;
        auto* current = p.column_hash;
        auto* next = current + count;
        column_blake_chunks<<<grid(count), threads, 0, hash_stream>>>(fold.sums, count, current, out.timing);
        while (count > column_hash_tail) {
            count /= 2;
            column_blake_parents<<<grid(count), threads, 0, hash_stream>>>(current, count, next);
            std::swap(current, next);
        }
        column_challenges<<<1, 32, 0, hash_stream>>>(fold.transcript, current, unsigned(count),
                                                    fold.prefix, s, out.timing);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        if ((err = cudaEventRecord(join, hash_stream)) != cudaSuccess) return err;
        column_row_images<<<grid(rows), threads, 0, stream>>>(
            fold.row_exponents, fold.powers, fold.row_images, rows);
        in.row_images = fold.row_images;
        in.prefix = fold.prefix;
    }
    const uint32_t* packed = in.packed ? in.packed : p.nibbles;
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
    if (fold.sums) {
        if (out.timing) mark_tree_ready<<<1, 1, 0, stream>>>(out.timing);
        const auto err = cudaStreamWaitEvent(stream, join, 0);
        if (err != cudaSuccess) return err;
    }
    reset<<<1, 32, 0, stream>>>(out.state, in.prefix, s, out.timing);
    F128* proof = out.messages;
    const unsigned tail_limit = std::min(p.tail_pairs, threads * 4u);
    for (int depth = int(t) - 1; depth >= 0; --depth) {
        const unsigned axes = s + t - unsigned(depth) - 1;
        const unsigned top = axes - 1;
        const unsigned split = std::min({s, 12u, top});
        make_eq(stream, out.state->point, p.low, 0, split);
        if (top > split) make_eq(stream, out.state->point, p.high, split, top - split);

        const bool leaf = depth == 0;
        F128* left = depth < 3 ? p.arena : p.arena + offset[depth];
        F128* right = left + pow2(depth < 3 ? top - unsigned(leaf) : axes);
        unsigned axis = top;
        bool pending = false;
        if (depth < 3) {
            if (depth == 0) first_compressed<0>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            if (depth == 1) first_compressed<1>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            if (depth == 2) first_compressed<2>(stream, p, groups, packed, s, split, axis, out.state, proof, out.timing);
            --axis;
            if (leaf) {
                // Emit round two before reading its challenge. Round three
                // recomputes the first fold from the packed leaves.
                dense<0, LeafMode::omit_store>(
                    stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                --axis;
                dense<0, LeafMode::recompute>(
                    stream, p, left, right, packed, s, split, axis, out.state, proof + 4, out.timing);
                --axis;
                pending = true;
            } else if (!fits_tail(axis, split, tail_limit)) {
                if (depth == 1) dense<1>(stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                if (depth == 2) dense<2>(stream, p, left, right, packed, s, split, axis, out.state, proof + 2, out.timing);
                --axis;
                pending = true;
            } else {
                F128* record = proof + 2;
                if (depth == 1) layer_tail<1><<<1, threads, 0, stream>>>(
                    left, right, p.low, p.high, split, axes, axis, 1, packed, p.tables, s, out.state, record, out.timing);
                if (depth == 2) layer_tail<2><<<1, threads, 0, stream>>>(
                    left, right, p.low, p.high, split, axes, axis, 1, packed, p.tables, s, out.state, record, out.timing);
                proof += 2 * (axes + 1);
                continue;
            }
        } else if (!fits_tail(axis, split, tail_limit)) {
            dense<3>(stream, p, left, right, packed, s, split, axis, out.state, proof, out.timing);
            --axis;
            pending = true;
        }
        while (!fits_tail(axis, split, tail_limit)) {
            F128* record = proof + 2 * (top - axis);
            dense<4>(stream, p, left, right, packed, s, split, axis, out.state, record, out.timing);
            --axis;
            pending = true;
        }
        layer_tail<><<<1, threads, 0, stream>>>(left, right, p.low, p.high, split, axes, axis,
                                             pending, nullptr, nullptr, s, out.state, proof + 2 * (top - axis), out.timing);
        proof += 2 * (axes + 1);
    }
    make_output_eq(stream, out.state->point + s, out.row_weights, t,
                   in.row_images, out.state, out.target);
    make_output_eq(stream, out.state->point, out.column_weights, s);
    return cudaGetLastError();
}

struct PostWorkspace {
    F128 *basis, *rows, *row_weights, *cols, *col_weights;
    F128 *low_eq, *row_eq, *col_eq, *batch_eq, *tables, *checks, *row_scale;
    F128 *ood_low, *ood_high, *retained, *partials;
    BlakeCv *key, *digest;
};

unsigned post_blocks(unsigned t, unsigned s, Index work) {
    const unsigned max_axis = t+s-2;
    const unsigned split = std::min(s,12u);
    const Index capacity = std::max(pow2(max_axis-split),
                                    pow2(max_axis-1-std::min(split,8u)));
    return unsigned(std::min({capacity, Index(8192), work}));
}

Index column_tile_words(unsigned row_log, unsigned col_log) {
    return std::min(pow2(row_log-7),col_log<10 ? Index(512) : Index(4096));
}

bool retain_ring(const GkrPlan& p, const Outputs& out) {
    const Index tiles=pow2(p.row_log-7)/column_tile_words(p.row_log,p.col_log);
    // Per column, write once and read twice for one tile. With several tiles,
    // write and read every partial, then write and read the joined contraction.
    const Index transfers=tiles==1 ? 3 : 2*(tiles+1);
    return out.ring.state && transfers*ring_bits*sizeof(F128) <= pow2(p.row_log)/8;
}

PostWorkspace post_workspace(const GkrPlan& p, const Outputs& out) {
    const unsigned t=p.row_log,s=p.col_log,suffix=t+s-7,ood_log=std::min(suffix,12u);
    auto* next=p.arena+pow2(suffix);
    const auto take=[&](Index n) {
        auto* result=next;
        next+=n;
        return result;
    };
    PostWorkspace w{};
    w.basis=p.arena; // The digest borrows this space until all its parents are reduced.
    w.rows=take(pow2(t)); w.row_weights=take(pow2(t));
    w.cols=take(pow2(s)); w.col_weights=take(pow2(s));
    w.low_eq=take(ring_bits); w.row_eq=take(pow2(t-7)); w.col_eq=take(pow2(s));
    w.batch_eq=take(ring_bits); w.tables=take(16*256);
    w.checks=take(post_blocks(t,s,8192)); w.row_scale=take(1);
    w.key=reinterpret_cast<BlakeCv*>(take(2)); w.digest=reinterpret_cast<BlakeCv*>(take(2));
    if (out.ring.ood_point) {
        w.ood_low=take(pow2(ood_log)); w.ood_high=take(pow2(suffix-ood_log));
    }
    if (retain_ring(p,out)) w.retained=take(pow2(s)*ring_bits);
    w.partials=next;
    return w;
}

void enqueue_post_digest(cudaStream_t stream, const PostWorkspace& w,
                          const Outputs& out, Index rows, Index cols) {
    const Index row_chunks=rows/64, total=row_chunks+cols/64;
    auto* current=reinterpret_cast<BlakeCv*>(w.basis);
    auto* next=current+total;
    post_blake_key<<<1,1,0,stream>>>(w.key);
    post_blake_chunks<<<grid(total),threads,0,stream>>>(
        out.row_weights,out.column_weights,row_chunks,total,w.key,current);
    for (Index count=total;count>1;count=ceil_div(count,2)) {
        post_blake_parents<<<grid(ceil_div(count,2)),threads,0,stream>>>(
            current,count,w.key,count==2 ? w.digest : next,out.post.timing);
        std::swap(current,next);
    }
}

void enqueue_post_finish(cudaStream_t stream, const GkrPlan& p, const Outputs& out,
                         const PostWorkspace& w, unsigned blocks, unsigned round) {
    post_finish<<<1,threads,0,stream>>>(p.partial,blocks,w.checks,w.digest,out.state,out.target,
        out.post.statement,out.post.statement_bytes,out.post.state,out.post.messages,round,out.post.timing);
}

template<bool Close>
void enqueue_post_axis(cudaStream_t stream,const GkrPlan& p,const Outputs& out,
                       const PostWorkspace& w,F128* values,F128* weights,unsigned log,unsigned first) {
    unsigned round=first;
    while (pow2(log)>post_tail_elements) {
        const Index pairs=pow2(--log-1);
        const unsigned blocks=post_blocks(p.row_log,p.col_log,ceil_div(pairs,threads));
        post_axis_fold<<<blocks,threads,0,stream>>>(values,weights,pairs,out.post.state,round,p.partial);
        enqueue_post_finish(stream,p,out,w,blocks,++round);
    }
    post_axis_tail<Close><<<1,threads,0,stream>>>(values,weights,log,round,w.row_scale,
        out.post.state,out.post.messages,out.post.timing);
}

void enqueue_post_columns(cudaStream_t stream,const GkrPlan& p,const Inputs& in,
                          const Outputs& out,const PostWorkspace& w) {
    const unsigned t=p.row_log,s=p.col_log;
    const Index width=pow2(t-7),columns=pow2(s);
    const Index tile_words=column_tile_words(t,s);
    const Index tiles=width/tile_words;
    make_output_eq(stream,out.post.state->point,w.low_eq,7);
    make_output_eq(stream,out.post.state->point+7,w.row_eq,t-7);
    if (w.retained) {
        auto* partials=tiles==1 ? w.retained : w.partials;
        ring_contract_bits<true><<<unsigned(columns*tiles),ring_bits,0,stream>>>(
            in.bits,w.row_eq,nullptr,t-7,width*columns,tile_words,tiles,partials);
        ring_join_columns<true><<<unsigned(columns),threads,0,stream>>>(
            partials,tiles,s,w.low_eq,out.column_weights,w.row_scale,
            tiles==1 ? nullptr : w.retained,w.cols,w.col_weights);
    } else {
        ring_byte_tables<<<16,256,0,stream>>>(w.low_eq,w.tables);
        const unsigned subgroup=unsigned(std::min(tile_words,Index(32)));
        ring_direct_columns<<<grid(columns*tiles*subgroup),threads,0,stream>>>(
            in.bits,w.row_eq,w.tables,width,tile_words,tiles,columns*tiles,subgroup,w.partials);
        if (tiles==1) {
            ring_join_short_columns<<<grid(columns),threads,0,stream>>>(
                w.partials,s,out.column_weights,w.row_scale,w.cols,w.col_weights);
        } else {
            ring_join_columns<false><<<unsigned(columns),threads,0,stream>>>(
                w.partials,tiles,s,nullptr,out.column_weights,w.row_scale,nullptr,w.cols,w.col_weights);
        }
    }
    if (out.post.timing) post_mark<<<1,1,0,stream>>>(out.post.timing,columns_ready);
    const unsigned blocks=post_blocks(t,s,ceil_div(columns/2,threads));
    post_axis_message<false><<<blocks,threads,0,stream>>>(
        w.cols,w.col_weights,columns/2,p.partial,nullptr);
    enqueue_post_finish(stream,p,out,w,blocks,t);
    enqueue_post_axis<true>(stream,p,out,w,w.cols,w.col_weights,s,t);
}

void enqueue_ring(cudaStream_t stream,const GkrPlan& p,const Inputs& in,const Outputs& out,
                  const PostWorkspace& w) {
    const auto& ring=out.ring;
    const unsigned t=p.row_log,s=p.col_log,suffix=t+s-7,ood_log=std::min(suffix,12u);
    const Index columns=pow2(s),words=pow2(suffix);
    make_output_eq(stream,out.post.state->point+t,w.col_eq,s);
    Index tiles=w.retained ? ceil_div(columns,ring_retained_tile) : ceil_div(words,ring_global_tile);
    if (w.retained) {
        ring_reduce_retained<<<unsigned(tiles),ring_bits,0,stream>>>(
            w.retained,w.col_eq,columns,w.partials);
    } else {
        ring_contract_bits<false><<<unsigned(tiles),ring_bits,0,stream>>>(
            in.bits,w.row_eq,w.col_eq,t-7,words,ring_global_tile,1,w.partials);
    }
    auto* input=w.partials;
    auto* output=w.partials+tiles*ring_bits;
    while (tiles>ring_reduce_tile) {
        const auto groups=ceil_div(tiles,ring_reduce_tile);
        ring_claim_reduce<<<dim3(4,unsigned(groups)),threads,0,stream>>>(input,tiles,output);
        std::swap(input,output);
        tiles=groups;
    }
    ring_claim_reduce<<<4,threads,0,stream>>>(input,tiles,ring.claims);
    ring_bind<<<1,threads,0,stream>>>(out.post.state,ring.statement,ring.statement_bytes,
        t+s,ring.claims,w.low_eq,ring.ood_value,ring.state);
    make_output_eq(stream,ring.state->batching_point,w.batch_eq,7);
    ring_byte_tables<<<16,256,0,stream>>>(w.batch_eq,w.tables);
    ring_target<<<1,threads,0,stream>>>(ring.claims,w.batch_eq,ring.ood_value,ring.state);
    if (ring.ood_point) {
        make_output_eq(stream,ring.ood_point,w.ood_low,ood_log);
        make_output_eq(stream,ring.ood_point+ood_log,w.ood_high,suffix-ood_log);
        ring_scale_ood<<<grid(pow2(suffix-ood_log)),threads,0,stream>>>(
            w.ood_high,pow2(suffix-ood_log),ring.state);
        ring_fill_basis<true><<<grid(words),threads,0,stream>>>(w.row_eq,w.col_eq,t-7,w.tables,
            w.ood_low,w.ood_high,ood_log,words,w.basis);
    } else {
        ring_fill_basis<false><<<grid(words),threads,0,stream>>>(w.row_eq,w.col_eq,t-7,w.tables,
            nullptr,nullptr,0,words,w.basis);
    }
    if (out.post.timing) post_mark<<<1,1,0,stream>>>(out.post.timing,ring_done);
}

cudaError_t enqueue_post(cudaStream_t stream,cudaStream_t hash_stream,cudaEvent_t fork,
                         cudaEvent_t join,const GkrPlan& p,const Inputs& in,const Outputs& out) {
    const auto w=post_workspace(p,out);
    const unsigned t=p.row_log,s=p.col_log;
    if (out.post.timing) post_mark<<<1,1,0,stream>>>(out.post.timing,post_start);
    auto error=cudaEventRecord(fork,stream);
    if (error!=cudaSuccess) return error;
    if ((error=cudaStreamWaitEvent(hash_stream,fork,0))!=cudaSuccess) return error;
    enqueue_post_digest(hash_stream,w,out,pow2(t),pow2(s));
    if ((error=cudaGetLastError())!=cudaSuccess) return error;
    if ((error=cudaEventRecord(join,hash_stream))!=cudaSuccess) return error;

    const Index rows=pow2(t),cols=pow2(s),tiles=ceil_div(cols,projection_columns);
    const unsigned low_log=std::min(s,projection_log);
    const Index tile_cols=pow2(low_log);
    const Index blocks=ceil_div(rows/4,(threads/32)*projection_row_groups)*tiles;
    auto* column_tables=w.partials+rows*tiles;
    const F128* low=out.column_weights;
    if (tiles>1) {
        make_output_eq(stream,out.state->point,w.cols,low_log);
        make_output_eq(stream,out.state->point+low_log,w.col_weights,s-low_log);
        low=w.cols;
    }
    post_projection_tables<<<grid(tile_cols*4),threads,0,stream>>>(low,tile_cols,column_tables);
    project_rows<<<unsigned(blocks),threads,0,stream>>>(
        p.nibbles,column_tables,rows,cols,tiles,w.partials);
    sum_projected_rows<<<unsigned(rows/32),threads,0,stream>>>(
        w.partials,w.rows,out.row_weights,w.row_weights,tiles,t,tiles>1 ? w.col_weights : nullptr);
    if (out.post.timing) post_mark<<<1,1,0,stream>>>(out.post.timing,projection_done);
    const unsigned first_blocks=post_blocks(t,s,ceil_div(rows/2,threads));
    post_axis_message<true><<<first_blocks,threads,0,stream>>>(
        w.rows,w.row_weights,rows/2,p.partial,w.checks);
    if ((error=cudaStreamWaitEvent(stream,join,0))!=cudaSuccess) return error;
    enqueue_post_finish(stream,p,out,w,first_blocks,0);
    enqueue_post_axis<false>(stream,p,out,w,w.rows,w.row_weights,t,0);
    if (out.post.timing) post_mark<<<1,1,0,stream>>>(out.post.timing,rows_done);
    enqueue_post_columns(stream,p,in,out,w);
    if (out.ring.state) enqueue_ring(stream,p,in,out,w);
    return cudaGetLastError();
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
    const auto& fold = in.columns;
    const bool integrated = fold.row_exponents || fold.powers || fold.transcript ||
                            fold.sums || fold.row_images || fold.prefix;
    if (integrated && (in.packed || in.row_images || in.prefix)) return false;
    const auto& post = out.post;
    const bool post_enabled = post.state || post.messages || post.statement || post.statement_bytes || post.timing;
    if (post_enabled && (!post.statement_bytes || !in.bits || in.packed ||
                         reinterpret_cast<uintptr_t>(in.bits)%alignof(uint4))) return false;
    const auto& ring = out.ring;
    const bool ring_enabled = ring.state || ring.claims || ring.statement || ring.statement_bytes ||
                              ring.ood_point || ring.ood_value;
    if (ring_enabled && (!post_enabled || !ring.statement_bytes ||
                         bool(ring.ood_point)!=bool(ring.ood_value))) return false;
    const Index table_bytes = pow2(t + s) / 8;
    const Range ranges[] = {
        {in.bits, integrated || !in.packed ? table_bytes : 0},
        {in.packed, in.packed ? table_bytes : 0},
        {integrated ? fold.row_images : in.row_images, pow2(t) * sizeof(F128)},
        {integrated ? fold.prefix : in.prefix, sizeof(GkrState)},
        {fold.row_exponents, integrated ? pow2(t) * sizeof(Integer128) : 0},
        {fold.powers, integrated ? 16 * 256 * sizeof(F128) : 0},
        {fold.transcript, integrated ? sizeof(ShakeState) : 0},
        {fold.sums, integrated ? pow2(s) * sizeof(Integer128) : 0},
        {out.state, sizeof(GkrState)}, {out.messages, message_count(t, s) * sizeof(F128)},
        {out.row_weights, pow2(t) * sizeof(F128)}, {out.column_weights, pow2(s) * sizeof(F128)},
        {out.target, sizeof(F128)}, {out.timing, out.timing ? sizeof(GkrTiming) : 0},
        {post.statement, post.statement_bytes},
        {post.state, post_enabled ? sizeof(PostState) : 0},
        {post.messages, post_enabled ? (2*(t+s)+1)*sizeof(F128) : 0},
        {post.timing, post.timing ? sizeof(PostTiming) : 0},
        {ring.statement, ring.statement_bytes},
        {ring.state, ring_enabled ? sizeof(RingState) : 0},
        {ring.claims, ring_enabled ? ring_bits*sizeof(F128) : 0},
        {ring.ood_point, ring.ood_point ? (t+s-7)*sizeof(F128) : 0},
        {ring.ood_value, ring.ood_value ? sizeof(F128) : 0},
    };
    for (unsigned i = 0; i < sizeof(ranges) / sizeof(*ranges); ++i) {
        if (!ranges[i].bytes) continue;
        if (!ranges[i].ptr) return false;
        for (unsigned j = 0; j < i; ++j) {
            if (ranges[j].bytes && overlaps(ranges[i], ranges[j])) return false;
        }
    }
    return true;
}

cudaError_t capture(GkrPlan& p, Inputs in, Outputs out) {
    if (in.columns.sums && !p.column_hash) {
        const Index chunks = pow2(p.col_log) / column_records_per_chunk;
        const auto error = allocate(&p.column_hash, chunks + (chunks > column_hash_tail ? chunks / 2 : 0));
        if (error != cudaSuccess) return error;
    }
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
    cudaStream_t hash_stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    if (out.post.state || in.columns.sums) {
        err = cudaStreamCreateWithFlags(&hash_stream, cudaStreamNonBlocking);
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&fork,cudaEventDisableTiming);
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&join,cudaEventDisableTiming);
    }
    if (err == cudaSuccess) err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err == cudaSuccess) {
        auto launch_error = enqueue(stream,hash_stream,fork,join,p,t,s,offset,in,out);
        if (launch_error == cudaSuccess && out.post.state)
            launch_error = enqueue_post(stream,hash_stream,fork,join,p,in,out);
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
    if (graph) cudaGraphDestroy(graph);
    if (join) cudaEventDestroy(join);
    if (fork) cudaEventDestroy(fork);
    if (hash_stream) cudaStreamDestroy(hash_stream);
    cudaStreamDestroy(stream);
    if (err==cudaSuccess) {
        p.ring_state=out.ring.state;
        p.ring_bits_input=p.ring_state ? in.bits : nullptr;
    }
    return err;
}

} // namespace

cudaError_t prepare_transcript(ShakeState* state, const uint8_t* bytes, uint64_t count,
                               cudaStream_t stream) {
    if (!state || (count && (!bytes || overlaps({state, sizeof(ShakeState)}, {bytes, count}))))
        return cudaErrorInvalidValue;
    init_transcript<<<1, 32, 0, stream>>>(state, bytes, count);
    return cudaGetLastError();
}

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
                      unsigned tail_pairs) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!valid_shape(t, s) || !tail_pairs || !disjoint(t, s, in, out))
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
    cudaError_t err;
    if ((!in.packed && (err = allocate(&p->nibbles, count / 32)) != cudaSuccess) ||
        (err = allocate(&p->tables, rows * 4)) != cudaSuccess ||
        (err = allocate(&p->products, rows * 8)) != cudaSuccess ||
        (err = allocate(&p->arena, count / 4)) != cudaSuccess ||
        (err = allocate(&p->low, pow2(split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->high, pow2(max_axis - split + 1) - 1)) != cudaSuccess ||
        (err = allocate(&p->partial, partial_count)) != cudaSuccess ||
        (err = allocate(&p->reduce_a, reduced_count)) != cudaSuccess ||
        (err = allocate(&p->reduce_b, reduced_count)) != cudaSuccess)
        return err;

    err = capture(*p, in, out);
    if (err == cudaSuccess) *result = p.release();
    return err;
}

cudaError_t launch(const GkrPlan* p, cudaStream_t stream) {
    return p ? cudaGraphLaunch(p->graph, stream) : cudaErrorInvalidValue;
}

void destroy(GkrPlan* p) { delete p; }

const F128* ring_basis(const GkrPlan* p) {
    return p && p->ring_state ? p->arena : nullptr;
}

OpeningScratch opening_scratch(const GkrPlan* p) {
    if (!p || !p->ring_state) return {};
    const Index count = pow2(p->row_log + p->col_log);
    const Index basis_words = count / 128;
    return {p->arena + basis_words, count / 4 - basis_words};
}

cudaError_t check_ring_basis(const GkrPlan* p, unsigned* valid, cudaStream_t stream) {
    if (!p || !p->ring_state || !valid) return cudaErrorInvalidValue;
    const Index words=pow2(p->row_log+p->col_log-7);
    Index blocks=post_blocks(p->row_log,p->col_log,ceil_div(words,threads));
    ring_basis_products<<<unsigned(blocks),threads,0,stream>>>(
        p->ring_bits_input,p->arena,words,p->partial);
    const auto* input=reduce_partials(stream,*p,blocks);
    ring_basis_check<<<1,threads,0,stream>>>(input,blocks,p->ring_state,valid);
    return cudaGetLastError();
}

} // namespace bitz_cuda
