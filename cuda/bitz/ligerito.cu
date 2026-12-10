#include "ligerito.cuh"
#include "blake3.cuh"
#include "shake.cuh"

namespace bitz_cuda {
namespace {

struct LigeritoGrind {
    uint32_t message[16];
    uint64_t base;
    uint64_t nonce;
    uint64_t attempts;
    uint32_t best;
    uint32_t valid;
};

constexpr unsigned block_threads = 256;
constexpr unsigned max_batch_log = 18;
constexpr uint32_t no_candidate = UINT32_MAX;
__device__ __constant__ constexpr char transcript_tag[] = "pcs/flock/pow/v1";
__device__ __constant__ constexpr char hash_tag[] = "bitz-pcs-pow-v1";
constexpr unsigned input_size = sizeof(hash_tag) - 1 + sizeof(F128) + sizeof(uint64_t);
static_assert(sizeof(hash_tag) - 1 == 15 && input_size == 39);

__device__ ShakeLane resume(const ShakeState& state) {
    ShakeLane lane(state);
    lane.reader = lane.lane < 25 ? state.reader[lane.lane] : 0;
    lane.read = state.read;
    return lane;
}

__device__ void prepare_grind(ShakeState* shake, unsigned difficulty, LigeritoGrind* work) {
    auto lane = resume(*shake);
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(transcript_tag), sizeof(transcript_tag) - 1);
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(&difficulty), sizeof(uint32_t));
    const F128 seed = lane.sample();
    lane.save(*shake);
    if (threadIdx.x != 0) return;

    uint32_t words[8]{};
    for (unsigned i = 0; i < sizeof(hash_tag) - 1; ++i)
        words[i / 4] |= uint32_t(hash_tag[i]) << (8 * (i % 4));
    const uint64_t parts[] = {seed.lo, seed.hi};
    for (unsigned j = 0; j < 2; ++j)
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned offset = sizeof(hash_tag) - 1 + 8 * j + i;
            words[offset / 4] |= uint32_t(uint8_t(parts[j] >> (8 * i))) << (8 * (offset % 4));
        }
    for (unsigned i = 0; i < 16; ++i) work->message[i] = i < 8 ? words[i] : 0;
    work->base = 0;
    work->nonce = 0;
    work->attempts = 0;
    work->best = no_candidate;
    work->valid = difficulty == 0;
}

__global__ void start_grind(ShakeState* shake, unsigned difficulty, LigeritoGrind* work) {
    prepare_grind(shake, difficulty, work);
}

// The input fits in one BLAKE3 block. The nonce starts at byte 31, so only
// words 7, 8 and 9 vary.
__device__ bool meets_difficulty(const LigeritoGrind* work, uint64_t nonce, unsigned difficulty) {
    uint32_t words[16]{};
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) words[i] = work->message[i];
    words[7] |= uint32_t(nonce) << 24;
    words[8] = uint32_t(nonce >> 8);
    words[9] = uint32_t(nonce >> 40);
    const auto digest = blake_compress(blake_iv_cv(), words, 0, input_size,
                                       chunk_start | chunk_end | root);
    const uint32_t first = __byte_perm(digest.word[0], 0, 0x0123);
    return __clz(first) >= int(difficulty);
}

__global__ void search_grind(LigeritoGrind* work, unsigned difficulty, unsigned count) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned best = no_candidate;
    if (index < count && meets_difficulty(work, work->base + index, difficulty)) best = index;
    best = __reduce_min_sync(0xffffffffu, best);
    if ((threadIdx.x & 31) == 0 && best != no_candidate) atomicMin(&work->best, best);
}

__global__ void end_batch(LigeritoGrind* work, unsigned count,
                          cudaGraphConditionalHandle condition) {
    if (work->attempts <= UINT64_MAX - count) work->attempts += count;
    else work->attempts = UINT64_MAX;
    if (work->best != no_candidate) {
        work->nonce = work->base + work->best;
        work->valid = 1;
        cudaGraphSetConditional(condition, 0);
    } else if (work->base > UINT64_MAX - count) {
        cudaGraphSetConditional(condition, 0);
    } else {
        work->base += count;
        cudaGraphSetConditional(condition, 1);
    }
}

__device__ void absorb_nonce(ShakeState* shake, const LigeritoGrind* work,
                                    uint64_t* proof_nonce, uint64_t* attempts) {
    if (!work->valid) return;
    auto lane = resume(*shake);
    const uint64_t nonce = work->nonce;
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
    lane.save(*shake);
    if (threadIdx.x == 0) {
        *proof_nonce = nonce;
        *attempts = work->attempts;
    }
}

__global__ void finish_grind(ShakeState* shake, const LigeritoGrind* work,
                             uint64_t* proof_nonce, uint64_t* attempts) {
    absorb_nonce(shake, work, proof_nonce, attempts);
}

// Small ranges fit inside one CTA. Avoid a graph loop and separate SHAKE
// nodes when the search is short. All lanes see the smallest hit in a batch.
__global__ void small_grind(ShakeState* shake, unsigned difficulty,
                             LigeritoGrind* work, uint64_t* proof_nonce, uint64_t* attempts) {
    __shared__ unsigned winner;
    if (threadIdx.x < 32) prepare_grind(shake, difficulty, work);
    __syncthreads();
    if (difficulty) {
        const unsigned count = 1u << min(difficulty, 8u);
        for (uint64_t base = 0;; base += count) {
            if (threadIdx.x == 0) winner = no_candidate;
            __syncthreads();
            unsigned found = no_candidate;
            if (threadIdx.x < count && meets_difficulty(work, base + threadIdx.x, difficulty))
                found = threadIdx.x;
            found = __reduce_min_sync(0xffffffffu, found);
            if ((threadIdx.x & 31) == 0 && found != no_candidate) atomicMin(&winner, found);
            __syncthreads();
            const unsigned best = winner;
            __syncthreads();
            if (threadIdx.x == 0)
                work->attempts = base > UINT64_MAX - count ? UINT64_MAX : base + count;
            if (best != no_candidate || base > UINT64_MAX - count) {
                if (threadIdx.x == 0 && best != no_candidate) {
                    work->nonce = base + best;
                    work->valid = 1;
                }
                break;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) absorb_nonce(shake, work, proof_nonce, attempts);
}

template<class Kernel, class... Args>
cudaError_t add_kernel(cudaGraphNode_t* out, cudaGraph_t graph, cudaGraphNode_t previous,
                       Kernel kernel, unsigned blocks, unsigned threads, Args... args) {
    void* pointers[] = {static_cast<void*>(&args)...};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(kernel);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.kernelParams = pointers;
    return cudaGraphAddKernelNode(out, graph, previous ? &previous : nullptr, previous ? 1 : 0,
                                  &params);
}

// Even zero difficulty consumes a seed and absorbs the eight-byte zero nonce.
cudaError_t add_ligerito_grind(cudaGraph_t graph, cudaGraphNode_t previous, ShakeState* shake,
                              unsigned difficulty, LigeritoGrind* work, uint64_t* proof_nonce,
                              uint64_t* attempts, cudaGraphNode_t* done) {
    if (difficulty > 32 || !shake || !work || !proof_nonce || !attempts || !done)
        return cudaErrorInvalidValue;
    if (difficulty <= 10)
        return add_kernel(done, graph, previous, small_grind, 1, block_threads, shake,
                          difficulty, work, proof_nonce, attempts);
    cudaGraphNode_t start;
    auto err = add_kernel(&start, graph, previous, start_grind, 1, 32, shake, difficulty, work);
    if (err != cudaSuccess) return err;
    cudaGraphNode_t last = start;
    if (difficulty) {
        cudaGraphConditionalHandle condition;
        err = cudaGraphConditionalHandleCreate(&condition, graph, 1, cudaGraphCondAssignDefault);
        if (err != cudaSuccess) return err;
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = condition;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        err = cudaGraphAddNode(&last, graph, &start, nullptr, 1, &params);
        if (err != cudaSuccess) return err;

        cudaGraph_t body = params.conditional.phGraph_out[0];
        const unsigned count = 1u << (difficulty < max_batch_log ? difficulty : max_batch_log);
        cudaGraphNode_t search, end;
        err = add_kernel(&search, body, nullptr, search_grind,
                         (count + block_threads - 1) / block_threads, block_threads,
                         work, difficulty, count);
        if (err != cudaSuccess) return err;
        err = add_kernel(&end, body, search, end_batch, 1, 1, work, count, condition);
        if (err != cudaSuccess) return err;
    }
    return add_kernel(done, graph, last, finish_grind, 1, 32, shake, work, proof_nonce, attempts);
}

} // namespace
} // namespace bitz_cuda

#include "vendor/flock-cuda/cuda-ghash/ntt_f128.cuh"
#include "vendor/flock-cuda/cuda-ghash/ntt_transpose.cuh"
#include "ligerito_kernels.cuh"

#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace bitz_cuda {
namespace {

constexpr unsigned reduction_blocks = 4096;
constexpr unsigned levels_max = 8;

unsigned blocks(Size length) {
    return unsigned((length + block_threads - 1) / block_threads);
}

unsigned ceil_log(unsigned length) {
    unsigned log = 0;
    for (unsigned n = length - 1; n; n >>= 1) ++log;
    return log;
}

void require(cudaError_t err) {
    if (err != cudaSuccess) throw err;
}

struct Ntt {
    TwiddleTable table;
    F128* data{};
    int* offsets{};
};

struct Commitment {
    const F128* codeword;
    const BlakeCv* tree;
    unsigned log_leaves;
    unsigned width;
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphNode_t last{};
    ~Graph() { if (graph) cudaGraphDestroy(graph); }

    template<class Kernel, class... Args>
    void node(Kernel kernel, unsigned grid, unsigned threads, Args... args) {
        cudaGraphNode_t next;
        require(add_kernel(&next, graph, last, kernel, grid, threads, args...));
        last = next;
    }

    void clear_field(F128* destination, Size length) {
        cudaMemsetParams p{};
        p.dst = destination;
        p.elementSize = 4;
        p.width = length * 4;
        p.height = 1;
        cudaGraphNode_t next;
        require(cudaGraphAddMemsetNode(&next, graph, last ? &last : nullptr, last ? 1 : 0, &p));
        last = next;
    }

    void grind(OpeningState* state, unsigned difficulty, LigeritoGrind* work,
               uint64_t* nonce, uint64_t* attempts) {
        cudaGraphNode_t next;
        auto* shake = reinterpret_cast<ShakeState*>(
            reinterpret_cast<char*>(state) + offsetof(OpeningState, shake));
        require(add_ligerito_grind(graph, last, shake, difficulty, work, nonce, attempts, &next));
        last = next;
    }
};

bool valid_input(LigeritoInputs in, const LigeritoLevel* levels, unsigned count) {
    if (!levels || !in.witness || !in.basis || !in.ring || !in.initial_codeword ||
        !in.initial_tree || in.log_words < 13 || in.log_words > max_dimension ||
        count < 2 || count > levels_max) return false;
    unsigned left = in.log_words;
    for (unsigned i = 0; i < count; ++i) {
        const auto& level = levels[i];
        if (left <= 5) return false;
        const unsigned folds = i == 0 ? 4 : std::min(3u, left - 5);
        if (level.folds != folds || level.log_inverse_rate != i + 1 ||
            level.query_grind > 32 || level.ood > (i != 0)) return false;
        left -= folds;
        if (!level.queries || level.queries > max_queries ||
            level.queries > (1u << (left + level.log_inverse_rate))) return false;
        for (unsigned j = 0; j < folds; ++j)
            if (!level.fold_grind[j] || level.fold_grind[j] > 32) return false;
    }
    return left == 5;
}

} // namespace

struct LigeritoPlan {
    cudaGraphExec_t graph{};
    std::vector<void*> allocations;
    LigeritoRecords records{};
    LigeritoOpening opens[levels_max]{};
    unsigned level_count{};

    ~LigeritoPlan() {
        if (graph) cudaGraphExecDestroy(graph);
        for (void* p : allocations) cudaFree(p);
    }

    template<class T>
    T* buffer(Size count) {
        allocations.push_back(nullptr);
        require(cudaMalloc(&allocations.back(), sizeof(T) * count));
        return static_cast<T*>(allocations.back());
    }

    Ntt ntt(int log_leaves) {
        Ntt out{build_twiddle_table(log_leaves)};
        out.data = buffer<F128>(out.table.data.size());
        out.offsets = buffer<int>(out.table.off.size());
        require(cudaMemcpy(out.data, out.table.data.data(), out.table.data.size() * sizeof(F128),
                           cudaMemcpyHostToDevice));
        require(cudaMemcpy(out.offsets, out.table.off.data(), out.table.off.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
        return out;
    }
};

struct CommitmentPlan {
    LigeritoPlan storage;
    CommitmentView view{};
};

namespace {

void add_encoding(Graph& graph, cudaStream_t stream, const Ntt& ntt, const F128* f,
                  unsigned log_words, const LigeritoLevel& level, F128* codeword) {
    const unsigned log_columns = log_words - level.folds;
    const unsigned log_leaves = log_columns + level.log_inverse_rate;
    const Size words = Size{1} << log_words;
    const bool source = ntt_can_fuse_source(log_columns) && log_columns != 8;
    if (!source)
        graph.node(copy_codeword, blocks(words << level.log_inverse_rate), block_threads,
                   f, codeword, words, words << level.log_inverse_rate);
    require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_ntt(codeword, ntt.data, ntt.table, level.log_inverse_rate, log_leaves,
               1 << level.folds, block_threads, source ? f : nullptr,
               source ? static_cast<long long>(words - 1) : -1, stream);
    Graph captured;
    require(cudaStreamEndCapture(stream, &captured.graph));
    cudaGraphNode_t next;
    require(cudaGraphAddChildGraphNode(&next, graph.graph, graph.last ? &graph.last : nullptr,
                                        graph.last ? 1 : 0, captured.graph));
    graph.last = next;
}

const BlakeCv* add_merkle(Graph& graph, const F128* codeword, BlakeCv* tree,
                          unsigned log_leaves, unsigned width) {
    Size nodes = Size{1} << log_leaves;
    graph.node(merkle_leaves, blocks(nodes), block_threads, codeword, tree, nodes, width);
    auto* children = tree;
    while (nodes > 1) {
        auto* parents = children + nodes;
        nodes /= 2;
        graph.node(merkle_parents, blocks(nodes), block_threads, children, parents, nodes);
        children = parents;
    }
    return children;
}

__device__ __constant__ char commit_tag[] = "bitz/pcs/commit/v1";
__device__ __constant__ char security_tag[] = "bitz/pcs/security/v1";
__device__ __constant__ char initial_ood_tag[] = "bitz/pcs/ood/v1";

__global__ void bind_commitment(const ShakeState* seed, const BlakeCv* root,
                                unsigned log_words, uint32_t profile, ShakeState* transcript,
                                F128* point) {
    auto lane = resume(*seed);
    const uint64_t bit_len = uint64_t{1} << (log_words + 7);
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(commit_tag), sizeof(commit_tag) - 1);
    absorb(lane, *root);
    lane.absorb_bytes(reinterpret_cast<const uint8_t*>(security_tag), sizeof(security_tag) - 1);
    absorb(lane, bit_len);
    absorb(lane, profile);
    if (point) {
        lane.absorb_bytes(reinterpret_cast<const uint8_t*>(initial_ood_tag), sizeof(initial_ood_tag) - 1);
        for (unsigned j = 0; j < log_words; ++j) {
            const F128 value = lane.sample();
            if (!threadIdx.x) point[j] = value;
        }
    }
    lane.save(*transcript);
}

constexpr unsigned ood_low = 10;

__global__ void commitment_weights(const F128* point, unsigned high_log, F128* low, F128* high) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (1u << ood_low)) low[i] = eq(point, ood_low, i);
    if (i < (1u << high_log)) high[i] = eq(point + ood_low, high_log, i);
}

__global__ void commitment_partial(const F128* witness, const F128* low, const F128* high,
                                  unsigned groups, F128* partial) {
    __shared__ F128 temporary[block_threads / 32];
    constexpr unsigned width = 1u << ood_low;
    F128 sum{};
    for (unsigned group = blockIdx.x; group < groups; group += gridDim.x) {
        F256 products{};
        for (unsigned i = threadIdx.x; i < width; i += block_threads)
            f256_xor(products, mul_unreduced_karatsuba(witness[Size(group) * width + i], low[i]));
        const F128 value = block_product(products, temporary);
        if (!threadIdx.x) sum = plus(sum, times(value, high[group]));
    }
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

__global__ void finish_commitment_ood(ShakeState* transcript, const F128* partial,
                                      unsigned count, F128* message) {
    __shared__ F128 temporary[block_threads / 32];
    F128 sum{};
    for (unsigned i = threadIdx.x; i < count; i += block_threads) sum = plus(sum, partial[i]);
    const F128 value = block_xor(sum, temporary);
    if (!threadIdx.x) *message = value;
    if (threadIdx.x < 32) {
        const F128 broadcast{lane_word(value.lo, 0), lane_word(value.hi, 0)};
        auto lane = resume(*transcript);
        absorb(lane, broadcast);
        lane.save(*transcript);
    }
}

void build_plan(LigeritoPlan& plan, LigeritoInputs in, const LigeritoLevel* levels, unsigned count,
                cudaStream_t stream) {
    Graph graph;
    require(cudaGraphCreate(&graph.graph, 0));

    const unsigned fold_count = in.log_words - 5;
    unsigned ood_count = 0;
    for (unsigned i = 0; i < count; ++i) ood_count += levels[i].ood;
    const unsigned message_count = 1 + fold_count + count - 1 + ood_count;
    auto* roots = plan.buffer<BlakeCv>(count);
    auto* messages = plan.buffer<F128>(2 * message_count);
    auto* ood = ood_count ? plan.buffer<F128>(ood_count) : nullptr;
    auto* residual = plan.buffer<F128>(32);
    auto* fold_nonces = plan.buffer<uint64_t>(fold_count);
    auto* query_nonces = plan.buffer<uint64_t>(count);
    auto* fold_attempts = plan.buffer<uint64_t>(fold_count);
    auto* query_attempts = plan.buffer<uint64_t>(count);
    auto* state = plan.buffer<OpeningState>(1);
    auto* grind = plan.buffer<LigeritoGrind>(1);
    auto* partial = plan.buffer<Arithmetic>(reduction_blocks);
    const auto* shake = reinterpret_cast<const ShakeState*>(
        reinterpret_cast<const char*>(state) + offsetof(OpeningState, shake));
    const auto* valid = reinterpret_cast<const unsigned*>(
        reinterpret_cast<const char*>(state) + offsetof(OpeningState, valid));
    plan.records = {reinterpret_cast<const uint8_t*>(roots), messages, ood, residual,
                    fold_nonces, query_nonces, fold_attempts, query_attempts, shake, valid,
                    message_count, ood_count, fold_count};
    plan.level_count = count;

    auto scratch = in.scratch;
    const auto field_buffer = [&plan, &scratch](Size words) {
        if (!scratch.words || scratch.length < words) return plan.buffer<F128>(words);
        auto* buffer = scratch.words;
        scratch.words += words;
        scratch.length -= words;
        return buffer;
    };
    F128* f_scratch[] = {field_buffer(Size{1} << (in.log_words - 1)),
                         field_buffer(Size{1} << (in.log_words - 2))};
    F128* b_scratch[] = {field_buffer(Size{1} << (in.log_words - 1)),
                         field_buffer(Size{1} << (in.log_words - 2))};
    const unsigned first_leaves = in.log_words - levels[0].folds + levels[0].log_inverse_rate;
    auto* introduced = field_buffer(Size{1} << first_leaves);
    F128* eq_low = nullptr;
    F128* eq_high = nullptr;
    if (ood_count) {
        const unsigned first_folded = in.log_words - levels[0].folds;
        eq_low = field_buffer(Size{1} << (first_folded / 2));
        eq_high = field_buffer(Size{1} << (first_folded - first_folded / 2));
    }

    F128* codewords[2]{};
    BlakeCv* trees[2]{};
    unsigned remaining = in.log_words;
    for (unsigned i = 0; i + 1 < std::min(3u, count); ++i) {
        remaining -= levels[i].folds;
        const unsigned log_leaves = remaining - levels[i+1].folds + levels[i+1].log_inverse_rate;
        codewords[i] = field_buffer(Size{1} << (remaining + levels[i+1].log_inverse_rate));
        trees[i] = reinterpret_cast<BlakeCv*>(field_buffer(((Size{2} << log_leaves) - 1) * 2));
    }

    const auto* witness = reinterpret_cast<const F128*>(in.witness);
    const auto* b = in.basis;
    const auto* initial_tree = reinterpret_cast<const BlakeCv*>(in.initial_tree);
    Commitment previous{in.initial_codeword, initial_tree, first_leaves, 1u << levels[0].folds};
    graph.node(open_begin, 1, 32, state, in.ring,
               initial_tree + ((Size{2} << first_leaves) - 2), roots);
    unsigned log_words = in.log_words, next_buffer = 0, fold_id = 0, message = 0, ood_id = 0;
    auto emit = [&](unsigned block_count, bool eval, bool glue) {
        auto* record = messages + 2 * message++;
        if (eval) graph.node(finish_message<true, true>, 1, block_threads, state, partial,
                             block_count, record, ood + ood_id++);
        else if (glue) graph.node(finish_message<false, true>, 1, block_threads, state, partial,
                                  block_count, record, static_cast<F128*>(nullptr));
        else graph.node(finish_message<false, false>, 1, block_threads, state, partial,
                        block_count, record, static_cast<F128*>(nullptr));
    };
    auto initial_blocks = std::min(reduction_blocks, blocks(Size{1} << (log_words - 1)));
    graph.node(partial_message<false, false>, initial_blocks, block_threads, witness, b,
               static_cast<F128*>(nullptr), static_cast<F128*>(nullptr),
               Size{1} << log_words, state, 0u, partial);
    emit(initial_blocks, false, false);

    for (unsigned i = 0; i < count; ++i) {
        const auto& level = levels[i];
        for (unsigned j = 0; j < level.folds; ++j) {
            const unsigned block_count = std::min(reduction_blocks, blocks(Size{1} << (log_words - 2)));
            graph.grind(state, level.fold_grind[j], grind, fold_nonces + fold_id, fold_attempts + fold_id);
            ++fold_id;
            graph.node(sample_fold, 1, 32, state, grind, j);
            graph.node(partial_message<true, false>, block_count, block_threads, witness, b,
                       f_scratch[next_buffer], b_scratch[next_buffer], Size{1} << log_words,
                       state, j, partial);
            witness = f_scratch[next_buffer];
            b = b_scratch[next_buffer];
            next_buffer ^= 1;
            --log_words;
            emit(block_count, false, false);
        }

        const bool final = i + 1 == count;
        const Size words = Size{1} << log_words;
        Commitment next{};
        if (final) graph.node(observe_residual, 1, 32, state, witness, residual);
        else {
            const auto& following = levels[i+1];
            const unsigned slot = i & 1;
            next = {codewords[slot], trees[slot], log_words - following.folds + following.log_inverse_rate,
                    1u << following.folds};
            const Ntt encoding = plan.ntt(next.log_leaves);
            add_encoding(graph, stream, encoding, witness, log_words, following, codewords[slot]);
            const auto* root = add_merkle(graph, next.codeword, trees[slot],
                                          next.log_leaves, next.width);
            graph.node(commit_root, 1, 32, state, root, roots + i + 1);
            if (following.ood) {
                const unsigned low = log_words / 2, high = log_words - low;
                graph.node(sample_ood, 1, 32, state, log_words);
                graph.node(eq_halves, blocks(Size{1} << high), block_threads,
                           eq_low, eq_high, state, low, high);
                graph.node(extend_eq, blocks(words), block_threads, introduced, eq_low, eq_high, low, words);
                const unsigned block_count = std::min(reduction_blocks, blocks(words / 2));
                graph.node(partial_message<false, true>, block_count, block_threads, witness,
                           introduced, static_cast<F128*>(nullptr), static_cast<F128*>(nullptr),
                           words, state, 0u, partial);
                emit(block_count, true, true);
                graph.node(update_basis, blocks(words), block_threads, const_cast<F128*>(b),
                           introduced, words, state);
            }
        }

        graph.grind(state, level.query_grind, grind, query_nonces + i, query_attempts + i);
        const unsigned leaves = 1u << previous.log_leaves;
        const unsigned alpha_count = ceil_log(level.queries);
        auto* rows = plan.buffer<F128>(Size(level.queries) * previous.width);
        auto* path = plan.buffer<BlakeCv>(Size(level.queries) * previous.log_leaves);
        auto* path_count = plan.buffer<unsigned>(1);
        plan.opens[i] = {rows, reinterpret_cast<const uint8_t*>(path), path_count,
                         level.queries, previous.width};
        graph.node(sample_queries, 1, 32, state, grind, leaves, level.queries, alpha_count, final);
        graph.node(gather_rows, blocks(Size(level.queries) * previous.width), block_threads,
                   state, previous.codeword, rows, previous.width, level.queries);
        graph.node(gather_path, 1, block_threads, state, previous.tree, path, path_count, leaves,
                   level.queries);
        if (final) graph.node(finish_opening, 1, 32, state, alpha_count);
        else {
            const Ntt transform = plan.ntt(previous.log_leaves);
            graph.node(alpha_weights, blocks(level.queries), block_threads, state,
                       level.queries, alpha_count);
            graph.clear_field(introduced, leaves);
            int layer = int(previous.log_leaves) - 1;
            if (previous.log_leaves >= 12) {
                graph.node(transpose_prefix, level.queries, 256, state, introduced, level.queries,
                           transform.data, transform.offsets, int(previous.log_leaves));
                layer -= 8;
            } else {
                graph.node(write_alpha, blocks(level.queries), block_threads, state, introduced,
                           level.queries);
            }
            for (; layer >= 0; --layer) {
                graph.node(transposed_ntt_layer, blocks(leaves / 2), block_threads, introduced,
                           transform.data + transform.table.off[layer], layer, int(previous.log_leaves));
            }
            const unsigned block_count = std::min(reduction_blocks, blocks(words / 2));
            graph.node(partial_message<false, false>, block_count, block_threads, witness,
                       introduced, static_cast<F128*>(nullptr), static_cast<F128*>(nullptr),
                       words, state, 0u, partial);
            emit(block_count, false, true);
            graph.node(update_basis, blocks(words), block_threads, const_cast<F128*>(b), introduced,
                       words, state);
        }
        previous = next;
    }
    require(cudaGraphInstantiate(&plan.graph, graph.graph, 0));
}

} // namespace

cudaError_t make_commitment_plan(CommitmentPlan** out, const uint32_t* witness,
                                 unsigned log_words, unsigned profile,
                                 const ShakeState* seed, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!witness || !seed || !stream || log_words < 13 || log_words > max_dimension ||
        (profile != 100 && profile != 128))
        return cudaErrorInvalidValue;
    try {
        auto plan = std::make_unique<CommitmentPlan>();
        auto& storage = plan->storage;
        Graph graph;
        require(cudaGraphCreate(&graph.graph, 0));

        // Both World profiles use four initial folds and rate 1/2.
        const LigeritoLevel first{4, 1};
        const unsigned log_leaves = log_words - first.folds + first.log_inverse_rate;
        const auto encoding = storage.ntt(log_leaves);
        auto* codeword = storage.buffer<F128>(Size{1} << (log_words + first.log_inverse_rate));
        auto* tree = storage.buffer<BlakeCv>((Size{2} << log_leaves) - 1);
        const auto* packed = reinterpret_cast<const F128*>(witness);
        add_encoding(graph, stream, encoding, packed, log_words, first, codeword);
        const auto* root = add_merkle(graph, codeword, tree, log_leaves, 1u << first.folds);

        auto* transcript = storage.buffer<ShakeState>(1);
        F128* point = profile == 100 ? storage.buffer<F128>(log_words) : nullptr;
        F128* message = nullptr;
        graph.node(bind_commitment, 1, 32, seed, root, log_words, profile, transcript, point);
        if (point) {
            const unsigned high_log = log_words - ood_low;
            const unsigned groups = 1u << high_log;
            const unsigned count = std::min(groups, reduction_blocks);
            auto* low = storage.buffer<F128>(1u << ood_low);
            auto* high = storage.buffer<F128>(groups);
            auto* partial = storage.buffer<F128>(count);
            message = storage.buffer<F128>(1);
            graph.node(commitment_weights, blocks(std::max(groups, 1u << ood_low)), block_threads,
                       point, high_log, low, high);
            graph.node(commitment_partial, count, block_threads, packed, low, high, groups, partial);
            graph.node(finish_commitment_ood, 1, block_threads, transcript, partial, count, message);
        }
        require(cudaGraphInstantiate(&storage.graph, graph.graph, 0));
        plan->view = {codeword, reinterpret_cast<const uint8_t*>(tree),
                      reinterpret_cast<const uint8_t*>(root), transcript, point, message};
        *out = plan.release();
        return cudaSuccess;
    } catch (cudaError_t err) {
        return err;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t launch_commitment(const CommitmentPlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->storage.graph, stream) : cudaErrorInvalidValue;
}

CommitmentView commitment_view(const CommitmentPlan* plan) {
    return plan ? plan->view : CommitmentView{};
}

void destroy_commitment(CommitmentPlan* plan) {
    delete plan;
}

cudaError_t prepare_ligerito_commitment(const uint32_t* witness, unsigned log_words,
                                       LigeritoLevel first, F128* codeword, uint8_t* tree,
                                       cudaStream_t stream) {
    if (!witness || !codeword || !tree || !stream || log_words < 13 ||
        log_words > max_dimension || first.folds != 4 || first.log_inverse_rate != 1)
        return cudaErrorInvalidValue;
    try {
        LigeritoPlan setup;
        Graph graph;
        require(cudaGraphCreate(&graph.graph, 0));
        const unsigned log_leaves = log_words - first.folds + first.log_inverse_rate;
        const Ntt encoding = setup.ntt(log_leaves);
        add_encoding(graph, stream, encoding, reinterpret_cast<const F128*>(witness), log_words,
                     first, codeword);
        add_merkle(graph, codeword, reinterpret_cast<BlakeCv*>(tree), log_leaves, 1u << first.folds);
        require(cudaGraphInstantiate(&setup.graph, graph.graph, 0));
        require(cudaGraphLaunch(setup.graph, stream));
        return cudaStreamSynchronize(stream);
    } catch (cudaError_t err) {
        return err;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t make_ligerito_plan(LigeritoPlan** out, LigeritoInputs inputs,
                              const LigeritoLevel* levels, unsigned count) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!valid_input(inputs, levels, count)) return cudaErrorInvalidValue;
    cudaStream_t stream{};
    const auto created = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (created != cudaSuccess) return created;
    cudaError_t result = cudaSuccess;
    try {
        auto plan = std::make_unique<LigeritoPlan>();
        build_plan(*plan, inputs, levels, count, stream);
        *out = plan.release();
    } catch (cudaError_t err) {
        result = err;
    } catch (const std::bad_alloc&) {
        result = cudaErrorMemoryAllocation;
    }
    cudaStreamDestroy(stream);
    return result;
}

cudaError_t launch_ligerito(const LigeritoPlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

LigeritoRecords ligerito_records(const LigeritoPlan* plan) {
    return plan ? plan->records : LigeritoRecords{};
}

LigeritoOpening ligerito_opening(const LigeritoPlan* plan, unsigned level) {
    return plan && level < plan->level_count ? plan->opens[level] : LigeritoOpening{};
}

void destroy_ligerito(LigeritoPlan* plan) {
    delete plan;
}

} // namespace bitz_cuda
