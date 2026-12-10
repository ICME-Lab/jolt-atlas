#include "terminal_opening.cuh"
#include "field_digest.cuh"
#include "kernel_common.cuh"
#include "commitment_math.cuh"

#include <algorithm>
#include <memory>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;

struct TerminalRows {
    Duplex transcript;
    unsigned success;
};

__global__ void project(EorInput input, unsigned degree, uint64_t* physical, size_t count, const EorRecords* records) {
    if (!records->success) return;
    const Stage1Input digits{input.digits, nullptr, nullptr, input.live_digits, input.digit_bits, 0, 0};
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        physical[i] = signed_digit(tensor_ring_digit(digits, i - i % degree, degree, i % degree)).c0;
}

__global__ void make_weights(const EorRecords* records, unsigned variables, unsigned ring_bits,
                             unsigned position_bits, unsigned positions, unsigned blocks, Ext* weights,
                             Ext* block_weights) {
    if (!records->success) return;
    const unsigned positional = min(position_bits, variables - ring_bits);
    const unsigned block_start = ring_bits + position_bits;
    const unsigned block_bits = variables > block_start ? variables - block_start : 0;
    const size_t end = block_weights ? max(positions, blocks) : positions;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < end; i += size_t(gridDim.x) * blockDim.x) {
        if (i < positions)
            weights[i] = (i >> positional) ? Ext{} : eq_table(records->point + ring_bits, positional, i);
        if (block_weights && i < blocks)
            block_weights[i] = (i >> block_bits) ? Ext{} : eq_table(records->point + min(block_start, variables), block_bits, i);
    }
}

__global__ void fold_positions(const EorRecords* records, const uint64_t* physical, size_t count,
                               unsigned degree, unsigned positions, unsigned blocks, const Ext* weights, uint64_t* rows) {
    if (!records->success) return;
    const unsigned mask = degree - 1, shift = degree / 4;
    for (size_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const size_t start = block * positions * degree;
        const unsigned live = unsigned(min(size_t(positions), (count - start) / degree));
        for (unsigned c = threadIdx.x; c < degree; c += blockDim.x) {
            uint64_t sum = 0;
            for (unsigned p = 0; p < live; ++p) {
                const uint64_t* ring = physical + start + p * degree;
                const Ext w = weights[p];
                // Ext2 coefficient c1 multiplies X^(D/4) - X^(3D/4) in the
                // negacyclic A ring. Include the sign at each wrapped shift.
                const auto left = ring[(c - shift) & mask];
                const auto right = ring[(c - 3 * shift) & mask];
                const uint64_t moved = c < shift ? sub(right, left) :
                    c < 3 * shift ? add(left, right) : sub(left, right);
                sum = add(sum, reduce_pair(wide(w.c0, ring[c]), wide(w.c1, moved)));
            }
            rows[block * degree + c] = sum;
        }
    }
}

__device__ void absorb_point(DuplexWarp& state, const EorRecords* eor, unsigned variables) {
    const unsigned lane = threadIdx.x;
    for (unsigned start = 0; start < 2 * variables; start += 32) {
        const unsigned take = min(32u, 2 * variables - start);
        uint64_t word = 0;
        if (lane < take) {
            const auto x = eor->point[(start + lane) / 2];
            word = lane & 1 ? x.c1 : x.c0;
        }
        state.absorb_words(word, take);
    }
}

__global__ void publish_point(const EorRecords* eor, unsigned variables, Duplex* checkpoint) {
    if (!eor->success) return;
    auto state = DuplexWarp(eor->transcript);
    absorb_point(state, eor, variables);
    state.store(*checkpoint);
}

__global__ void split_trace_digits(const EorRecords* eor, const uint64_t* rows, size_t count, unsigned degree,
                                    unsigned planes, CommitDecomposition decomposition, int8_t* output) {
    if (!eor->success) return;
    const unsigned stride = degree * planes;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t row = i / stride;
        const auto c = rows[row * degree + i % degree];
        output[i] = int8_t(commit_digit(c, (i % stride) / degree, decomposition));
    }
}

__global__ void publish_rows(const EorRecords* eor, unsigned variables, const uint64_t* fields, size_t prefix,
                             unsigned degree, uint64_t* proof, TerminalRows* out) {
    if (!eor->success) {
        if (!threadIdx.x) out->success = 0;
        return;
    }
    const unsigned lane = threadIdx.x;
    auto state = DuplexWarp(eor->transcript);
    absorb_point(state, eor, variables);
    for (size_t start = 0; start < prefix; start += 32) {
        const unsigned take = unsigned(min(size_t{32}, prefix - start));
        uint64_t word = 0;
        if (lane < take) {
            word = fields[start + lane];
            proof[start + lane] = word;
        }
        state.absorb_words(word, take);
    }
    const uint64_t digest = field_digest_lane(fields + prefix, degree);
    if (lane < 4) proof[prefix + lane] = digest;
    state.absorb_words(digest, 4);
    state.store(out->transcript);
    if (!lane) out->success = 1;
}

unsigned blocks_for(size_t count) {
    return unsigned(std::min<size_t>(4096, (count - 1) / threads + 1));
}

} // namespace

cudaError_t record_evaluation_trace(const EvaluationTraceRows& t, cudaStream_t stream) {
    if (!t.eor || !t.input.digits || !t.degree || t.degree < 32 || t.degree > 2048 ||
        t.input.ring_bits >= 32 || (1u << t.input.ring_bits) != t.degree ||
        t.input.variables < t.input.ring_bits || t.input.variables > 32 || !t.positions ||
        (t.positions & (t.positions - 1)) || !t.blocks || !t.physical || !t.folded || !t.weights ||
        !t.input.live_digits || t.physical_count < t.input.live_digits ||
        t.physical_count - t.input.live_digits >= t.degree || t.physical_count % t.degree ||
        (t.physical_count - 1) / (size_t(t.positions) * t.degree) + 1 != t.blocks)
        return cudaErrorInvalidValue;
    project<<<blocks_for(t.physical_count), threads, 0, stream>>>(t.input, t.degree, t.physical, t.physical_count, t.eor);
    const unsigned size = t.block_weights ? std::max(t.positions, t.blocks) : t.positions;
    make_weights<<<blocks_for(size), threads, 0, stream>>>(t.eor, t.input.variables, t.input.ring_bits,
        __builtin_ctz(t.positions), t.positions, t.blocks, t.weights, t.block_weights);
    fold_positions<<<std::min(4096u, t.blocks), threads, 0, stream>>>(t.eor, t.physical, t.physical_count,
        t.degree, t.positions, t.blocks, t.weights, t.folded);
    if (t.checkpoint) publish_point<<<1, 32, 0, stream>>>(t.eor, t.input.variables, t.checkpoint);
    return cudaGetLastError();
}

cudaError_t record_evaluation_trace_digits(const EvaluationTraceRows& t, unsigned degree,
                                            unsigned planes, unsigned bits, int8_t* out, cudaStream_t stream) {
    if (!t.eor || !t.folded || !t.blocks || !degree || t.degree % degree || !out ||
        !planes || !bits || bits > 8 || planes > (64 + bits - 1) / bits) return cudaErrorInvalidValue;
    const size_t count = size_t(t.blocks) * t.degree * planes;
    split_trace_digits<<<blocks_for(count), threads, 0, stream>>>(t.eor, t.folded, count, degree, planes,
        commit_decomposition(planes, bits), out);
    return cudaGetLastError();
}

struct TerminalOpeningPlan {
    EorPlan* eor{};
    EorRecords* eor_records{};
    TerminalRows* rows{};
    FoldSearchPlan* search{};
    FoldSearchRecords* search_records{};
    TerminalPlan* encoder{};
    TerminalRecords* terminal_records{};
    Ext* weights{};
    uint64_t* physical{}, *folded{}, *e_wire{};
    int64_t* response{};
    FoldTerm* challenges{};
    uint8_t* nonces{}, *z_wire{};
    OpeningFragment fragments[terminal_opening_fragment_count]{};
};

cudaError_t append_terminal_opening(TerminalOpeningPlan** out, TerminalOpeningInput input,
                                    cudaGraph_t graph, cudaGraphNode_t before, cudaGraphNode_t* after,
                                    OpeningTailTiming* timing) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    const auto s = input.stream;
    const auto b = input.bounds;
    const unsigned degree = s.ambient_degree;
    const auto opening = input.opening;
    if (!graph || !after || degree < 32 || degree > 2048 || (degree & (degree - 1)) ||
        s.degree != degree || !input.positions || (input.positions & (input.positions - 1)) ||
        !input.blocks || input.blocks != s.count ||
        !opening.live_digits || opening.live_digits > SIZE_MAX - degree ||
        opening.live_digits % 2 || !opening.variables || opening.variables > 32 ||
        opening.ring_bits != unsigned(__builtin_ctz(degree)) ||
        opening.variables < opening.ring_bits || !input.inner_digit_planes ||
        !input.inner_digit_bits || input.inner_digit_bits > 16 ||
        b.negative != b.positive || !b.rice_width || b.rice_width > 63 || !b.rice_payload_bytes)
        return cudaErrorInvalidValue;
    const size_t physical_count = (opening.live_digits + degree - 1) / degree * degree;
    const size_t per_block = size_t(input.positions) * degree;
    if ((physical_count - 1) / per_block + 1 != input.blocks) return cudaErrorInvalidValue;
    unsigned geometry_bits = opening.ring_bits + __builtin_ctz(input.positions);
    for (unsigned range = input.blocks - 1; range; range >>= 1) ++geometry_bits;
    if (opening.variables > geometry_bits) return cudaErrorInvalidValue;
    const size_t z_count = per_block * input.inner_digit_planes;
    if (z_count >= INT32_MAX || unsigned(s.pm1 + s.pm2) > degree || !(s.pm1 + s.pm2))
        return cudaErrorInvalidValue;
    const size_t row_count = size_t(input.blocks) * degree;
    const size_t prefix = row_count - degree;
    const size_t e_bytes = (prefix + 4) * sizeof(uint64_t);

    std::unique_ptr<TerminalOpeningPlan, decltype(&free_terminal_opening)> plan(new (std::nothrow) TerminalOpeningPlan,
                                                                                free_terminal_opening);
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = cudaMalloc(&plan->eor_records, sizeof(EorRecords));
    if (status == cudaSuccess) status = cudaMalloc(&plan->rows, sizeof(TerminalRows));
    if (status == cudaSuccess) status = cudaMalloc(&plan->search_records, sizeof(FoldSearchRecords));
    if (status == cudaSuccess) status = cudaMalloc(&plan->terminal_records, sizeof(TerminalRecords));
    if (status == cudaSuccess) status = cudaMalloc(&plan->physical, physical_count * sizeof(uint64_t));
    if (status == cudaSuccess) status = cudaMalloc(&plan->folded, row_count * sizeof(uint64_t));
    if (status == cudaSuccess) status = cudaMalloc(&plan->weights, size_t(input.positions) * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->e_wire, e_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&plan->nonces, 12);
    if (status == cudaSuccess) status = cudaMalloc(&plan->response, z_count * sizeof(int64_t));
    if (status == cudaSuccess) status = cudaMalloc(&plan->challenges, size_t(s.count) * (s.pm1 + s.pm2) * sizeof(FoldTerm));
    if (status == cudaSuccess) status = prepare_eor(&plan->eor, opening, plan->eor_records);
    if (status == cudaSuccess) status = prepare_terminal(&plan->encoder,
        {plan->response, &plan->search_records->transcript, unsigned(z_count), b.rice_low_bits, b.rice_width,
         b.rice_payload_bytes, b.negative, b.l2_sq_cap, b.check_l2, &plan->search_records->success},
        plan->terminal_records);
    const size_t z_bytes = terminal_proof_capacity(plan->encoder);
    if (status == cudaSuccess) status = cudaMalloc(&plan->z_wire, z_bytes);

    cudaGraph_t prelude{}, suffix{};
    cudaStream_t stream{};
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_eor(plan->eor, stream);
        if (status == cudaSuccess)
            status = record_evaluation_trace({opening, plan->eor_records, physical_count, degree, input.positions,
                input.blocks, plan->physical, plan->folded, plan->weights}, stream);
        if (status == cudaSuccess) {
            publish_rows<<<1, 32, 0, stream>>>(plan->eor_records, opening.variables, plan->folded, prefix, degree,
                plan->e_wire, plan->rows);
            status = cudaGetLastError();
        }
        const auto end = cudaStreamEndCapture(stream, &prelude);
        if (status == cudaSuccess) status = end;
    }

    cudaGraphNode_t rows_node{}, search_node{};
    if (timing) mark_opening_time(status, graph, before, &timing->begin);
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&rows_node, graph,
        before ? &before : nullptr, before ? 1 : 0, prelude);
    if (timing) mark_opening_time(status, graph, rows_node, &timing->rows);
    const FoldSearchResponse response{{plan->physical, physical_count, nullptr, nullptr, 0, input.blocks,
        input.positions, degree, input.inner_digit_planes, input.inner_digit_bits, false,
        input.inner_digit_planes == 1}, 0, plan->response};
    const FoldSearchGroup group{s, plan->challenges, &response, 1, b};
    if (status == cudaSuccess) status = append_fold_search(&plan->search, graph, rows_node, &search_node,
        &plan->rows->transcript, input.fold_work, input.grind_blocks, &group, 1, plan->search_records, plan->nonces,
        &plan->rows->success);
    if (timing) mark_opening_time(status, graph, search_node, &timing->search);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_terminal(plan->encoder, plan->z_wire, z_bytes, stream);
        const auto end = cudaStreamEndCapture(stream, &suffix);
        if (status == cudaSuccess) status = end;
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(after, graph, &search_node, 1, suffix);
    if (timing) mark_opening_time(status, graph, *after, &timing->response);
    if (prelude) cudaGraphDestroy(prelude);
    if (suffix) cudaGraphDestroy(suffix);
    if (status != cudaSuccess) return status;

    plan->fragments[0] = {plan->eor_records->proof, eor_proof_capacity, &plan->eor_records->proof_size,
        nullptr, &plan->eor_records->success};
    plan->fragments[1] = {reinterpret_cast<uint8_t*>(plan->e_wire), e_bytes, nullptr, nullptr, &plan->rows->success};
    plan->fragments[2] = {plan->nonces, 12, &plan->search_records->proof_size, nullptr, &plan->search_records->success};
    plan->fragments[3] = {plan->z_wire, z_bytes, &plan->terminal_records->proof_size, nullptr, &plan->terminal_records->success};
    *out = plan.release();
    return cudaSuccess;
}

const OpeningFragment* terminal_opening_fragments(const TerminalOpeningPlan* plan) {
    return plan ? plan->fragments : nullptr;
}

void free_terminal_opening(TerminalOpeningPlan* p) {
    if (!p) return;
    free_eor(p->eor);
    free_fold_search(p->search);
    free_terminal(p->encoder);
    cudaFree(p->eor_records);
    cudaFree(p->rows);
    cudaFree(p->search_records);
    cudaFree(p->terminal_records);
    cudaFree(p->weights);
    cudaFree(p->physical);
    cudaFree(p->folded);
    cudaFree(p->e_wire);
    cudaFree(p->response);
    cudaFree(p->challenges);
    cudaFree(p->nonces);
    cudaFree(p->z_wire);
    delete p;
}

} // namespace akita_cuda
