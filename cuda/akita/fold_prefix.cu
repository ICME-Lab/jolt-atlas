#include "duplex.cuh"
#include "fold_prefix.cuh"
#include "kernel_common.cuh"
#include "opening_kernels.cuh"
#include "proof_wire.cuh"
#include "workspace.cuh"

#include <algorithm>
#include <new>
#include <utility>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, window_bits = 8, window_size = 1 << window_bits;
constexpr unsigned max_windows = 5;  // Two independently split parts of at most 32 bits total

struct State {
    Duplex transcript;
    Ext eta, beta, gamma, claim;
    uint64_t nonces[3];
    unsigned valid, sumcheck_ok;
};

struct WindowShape {
    unsigned low, high;

    AKITA_HD unsigned groups(unsigned bits) const { return (bits + window_bits - 1) / window_bits; }
    AKITA_HD unsigned count() const { return groups(low) + groups(high); }

    __device__ Ext eval(const Ext* tables, unsigned bits, size_t index) const {
        Ext weight{1, 0};
        for (unsigned offset = 0; offset < bits; offset += window_bits) {
            const unsigned width = min(window_bits, bits - offset);
            weight = weight * tables[index & ((1u << width) - 1)];
            tables += window_size;
            index >>= width;
        }
        return weight;
    }

    __device__ const Ext* upper(const Ext* tables) const { return tables + groups(low) * window_size; }
};

__global__ void begin_stage2(const Stage1Records* first, State* state) {
    DuplexWarp(first->transcript).store(state->transcript);
    const unsigned i = threadIdx.x;
    if (i < 3) state->nonces[i] = 0;
    if (i == 0) {
        state->eta = {};
        state->beta = {};
        state->valid = first->success;
    }
}

// Akita emits no field atom between these device challenges: each scheduled
// work site operates on the checkpoint left by the preceding challenge.
__global__ void draw_stage2(State* state, unsigned mask, const Stage1Records* first,
                            const Ext* relation, const Ext* opening, bool physical) {
    DuplexWarp transcript(state->transcript);
    const unsigned lane = threadIdx.x;
    bool valid = true;
    if (mask & 1) {
        Ext eta{};
        valid &= transcript.challenge(eta);
        if (lane == 0) state->eta = eta;
    }
    if (mask & 2) {
        Ext beta{};
        valid &= transcript.challenge(beta);
        if (lane == 0) state->beta = beta;
    }
    if (mask & 4) {
        Ext gamma{};
        valid &= transcript.challenge(gamma);
        if (lane == 0) {
            state->gamma = gamma;
            state->claim = *relation + *opening + gamma * first->range_image;
            if (physical) state->claim = state->claim + state->eta * first->norm_evaluation;
        }
    }
    transcript.store(state->transcript);
    if (lane == 0 && !valid) state->valid = 0;
}

__global__ void make_windows(const Ext* point, Ext* output, WindowShape shape) {
    const unsigned group = blockIdx.x;
    const unsigned first_high = shape.groups(shape.low);
    const bool high = group >= first_high;
    const unsigned offset = (high ? group - first_high : group) * window_bits;
    const unsigned width = min(window_bits, (high ? shape.high : shape.low) - offset);
    if (threadIdx.x < (1u << width))
        output[group * window_size + threadIdx.x] = eq_table(point + (high ? shape.low : 0) + offset,
                                                            width, threadIdx.x);
}

__global__ void prepare_sparse_weights(const Ext* linear, const uint8_t* support,
                                       const uint32_t* indices, size_t count,
                                       WindowShape shape, const Ext* tables,
                                       const State* state, SparseWeight* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Ext binary{};
    if (support && support[i]) {
        const size_t index = indices[i];
        binary = state->beta * shape.eval(shape.upper(tables), shape.high, index >> shape.low);
        if (shape.low) binary = binary * shape.eval(tables, shape.low, index);
    }
    output[i] = {linear ? linear[i] : Ext{}, binary};
}

__global__ void norm_coefficients(Ext* output, unsigned count, WindowShape shape, const Ext* tables) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = shape.eval(tables, shape.low, i);
}

__device__ Ext basis_power(unsigned limb, unsigned bits) {
    // build_physical has already bounded total limb width to 126 bits.
    const unsigned power = limb * bits;
    return {reduce(power < 64 ? Wide{uint64_t{1} << power, 0} : Wide{0, uint64_t{1} << (power - 64)}), 0};
}

template <bool factored>
__global__ void norm_segment(PhysicalSegment segment, unsigned ring, unsigned limbs, unsigned basis_bits,
                             WindowShape shape, const Ext* tables, const State* state, Ext* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t width = factored ? ring >> shape.low : ring;
    if (i >= (segment.length >> shape.low) * limbs) return;
    const size_t row = i / (width * limbs), column = i % width;
    const unsigned limb = unsigned(i / width % limbs);
    const size_t response = (segment.response_offset >> shape.low) + row * width + column;
    const size_t witness = (segment.witness_offset >> shape.low) + i;
    const Ext factor = state->eta * basis_power(limb, basis_bits)
                     * shape.eval(shape.upper(tables), shape.high, response);
    if constexpr (factored) output[witness] = factor;
    else output[witness] = output[witness] + factor;
}

__global__ void finish_stage2(const State* state, Stage2Records* records, unsigned variables, unsigned mask) {
    const unsigned i = threadIdx.x;
    if (i < 32) {
        const auto eval = records->witness_evaluation;
        DuplexWarp transcript(records->transcript);
        transcript.absorb_words(i == 0 ? eval.c0 : eval.c1, 2);
        transcript.store(records->transcript);
    }
    unsigned offset = 0;
    for (unsigned j = 0; j < 3; ++j)
        if (mask >> j & 1) offset = encode_nonce(records->proof, offset, state->nonces[j]);
    const unsigned words = 3 * variables;
    for (unsigned j = i; j < words; j += blockDim.x) {
        const auto& round = records->rounds[j / 3];
        const Ext value = j % 3 == 0 ? round.constant : j % 3 == 1 ? round.quadratic : round.cubic;
        encode_extension(records->proof + offset + j * sizeof(Ext), value);
    }
    if (i == 0) {
        encode_extension(records->proof + offset + words * sizeof(Ext), records->witness_evaluation);
        records->success = state->valid && state->sumcheck_ok;
        records->proof_size = records->success ? offset + (words + 1) * sizeof(Ext) : 0;
    }
}

template <typename T>
cudaError_t allocate(T*& output, size_t count = 1) {
    return scratch_allocate(reinterpret_cast<void**>(&output), count * sizeof(T));
}

size_t blocks(size_t count) { return (count + threads - 1) / threads; }

}  // namespace

struct FoldPrefixPlan {
    Stage1ProofPlan* first{};
    Stage2Plan* second{};
    Stage3Plan* third{};
    cudaGraphExec_t graph{};
    State* state{};
    GrindWork* grind{};
    Ext* tables{};
    uint32_t* indices{};
    SparseWeight* sparse{};
    Ext* norm_coefficients{};
    Ext* norm_lanes{};
    Ext* dense{};
};

void free_fold_prefix(FoldPrefixPlan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    free_stage1_proof(plan->first);
    free_stage2(plan->second);
    free_stage3(plan->third);
    scratch_release(plan->state);
    scratch_release(plan->grind);
    scratch_release(plan->tables);
    scratch_release(plan->indices);
    scratch_release(plan->sparse);
    scratch_release(plan->norm_coefficients);
    scratch_release(plan->norm_lanes);
    scratch_release(plan->dense);
    delete plan;
}

namespace {

struct NormShape {
    bool factored;
    size_t live;
};

cudaError_t norm_shape(PhysicalSchedule layout, size_t width, NormShape& shape) {
    shape = {layout.ring % width == 0, 0};
    // Segment order determines the physical response addresses, but only
    // their disjoint witness ranges matter to concurrent writes.
    std::vector<std::pair<size_t, size_t>> ranges;
    try {
        ranges.reserve(layout.count);
        for (size_t i = 0; i < layout.count; ++i) {
            const auto seg = layout.segments[i];
            const size_t end = seg.witness_offset + seg.length * layout.limbs;
            ranges.emplace_back(seg.witness_offset, end);
            shape.live = std::max(shape.live, end);
            shape.factored &= seg.witness_offset % width == 0 && seg.response_offset % width == 0;
        }
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i - 1].second > ranges[i].first) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t capture_second(FoldPrefixPlan& plan, Stage1Schedule first_schedule, Stage2Schedule schedule,
                           Stage2Relation relation, Stage1Records* first, Stage2Records* second,
                           Stage2Input input, Stage2Output output, NormShape norm, unsigned grind_blocks,
                           cudaStream_t stream, cudaGraph_t* graph) {
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;

    auto* state = plan.state;
    begin_stage2<<<1, 32, 0, stream>>>(first, state);
    const bool physical = first_schedule.physical.length != 0;
    const auto draw = [&](unsigned mask) {
        draw_stage2<<<1, 32, 0, stream>>>(state, mask, first, relation.relation_claim,
                                         relation.opening_claim, physical);
    };
    // A nonzero work site consumes the checkpoint after earlier challenges.
    const unsigned work[] = {schedule.l2_virtual_work, schedule.compression_work, schedule.batch_work};
    const unsigned active = unsigned(physical) | (unsigned(schedule.compressed) << 1) | 4;
    unsigned pending = 0;
    for (unsigned slot = 0; slot < 3 && status == cudaSuccess; ++slot) {
        const unsigned bit = 1u << slot;
        if (!(active & bit)) continue;
        if (work[slot]) {
            if (pending) draw(pending);
            pending = 0;
            status = record_grind(&state->transcript, work[slot], grind_blocks, plan.grind,
                                  state->nonces + slot, &state->valid, stream);
        }
        pending |= bit;
    }
    if (status == cudaSuccess) {
        draw(pending);
        const unsigned low_bits = physical && norm.factored ? schedule.coefficient_bits : 0;
        const WindowShape shape{low_bits, first_schedule.variables - low_bits};
        if (physical || relation.binary_support)
            make_windows<<<shape.count(), window_size, 0, stream>>>(first->point, plan.tables, shape);
        if (relation.sparse_count) {
            prepare_sparse_weights<<<blocks(relation.sparse_count), threads, 0, stream>>>(
                relation.sparse_linear, relation.binary_support, plan.indices, relation.sparse_count,
                shape, plan.tables, state, plan.sparse);
        }
        if (physical) {
            const auto& layout = first_schedule.physical;
            if (norm.factored) {
                const unsigned width = 1u << low_bits;
                norm_coefficients<<<blocks(width), threads, 0, stream>>>(
                    plan.norm_coefficients, width, shape, plan.tables);
                status = cudaMemsetAsync(plan.norm_lanes, 0, input.trace.live_lanes * sizeof(Ext), stream);
            } else {
                const size_t live = !relation.linear_weight ? 0 : relation.linear_weight_live
                    ? relation.linear_weight_live : size_t{1} << first_schedule.variables;
                if (live)
                    status = cudaMemcpyAsync(plan.dense, relation.linear_weight, live * sizeof(Ext),
                                             cudaMemcpyDeviceToDevice, stream);
                if (status == cudaSuccess && live < input.linear_weight_live)
                    status = cudaMemsetAsync(plan.dense + live, 0, (input.linear_weight_live - live) * sizeof(Ext), stream);
            }
            for (size_t i = 0; i < layout.count && status == cudaSuccess; ++i) {
                const auto segment = layout.segments[i];
                const size_t grid = blocks((segment.length >> low_bits) * layout.limbs);
                if (norm.factored)
                    norm_segment<true><<<grid, threads, 0, stream>>>(segment, layout.ring, layout.limbs,
                        layout.basis_bits, shape, plan.tables, state, plan.norm_lanes);
                else
                    norm_segment<false><<<grid, threads, 0, stream>>>(segment, layout.ring, layout.limbs,
                        layout.basis_bits, shape, plan.tables, state, plan.dense);
            }
        }
    }
    if (status == cudaSuccess) status = record_stage2(plan.second, input, output, stream);
    if (status == cudaSuccess) {
        const unsigned mask = bool(schedule.l2_virtual_work) | (unsigned(bool(schedule.compression_work)) << 1)
                            | (unsigned(bool(schedule.batch_work)) << 2);
        finish_stage2<<<1, 128, 0, stream>>>(state, second, first_schedule.variables, mask);
        status = cudaGetLastError();
    }
    const auto end = cudaStreamEndCapture(stream, graph);
    return status == cudaSuccess ? end : status;
}

}  // namespace

static cudaError_t prepare_fold_prefix(FoldPrefixPlan** result, Stage1Schedule first_schedule, Stage2Schedule schedule,
                              const Stage1Source* source, Stage2Relation relation,
                              Stage1Records* first, Stage2Records* second,
                              const Stage3Setup* setup, Stage3Records* third, const FoldPrefixEvents* events,
                              cudaGraph_t* child, FoldPrefixTiming* timing) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (events && (!events->begin || !events->after_first || !events->after_second ||
                   (setup && !events->after_third))) return cudaErrorInvalidValue;
    const auto variables = first_schedule.variables;
    const bool physical = first_schedule.physical.length != 0;
    if (!first || !second || bool(setup) != bool(third) || !relation.relation_claim || !relation.opening_claim ||
        variables == 0 || variables > 32 || schedule.coefficient_bits > variables ||
        (setup && setup->stage2_coefficient_bits != schedule.coefficient_bits) ||
        schedule.l2_virtual_work > 57 || schedule.compression_work > 57 || schedule.batch_work > 57 ||
        (!physical && schedule.l2_virtual_work) || (!schedule.compressed && schedule.compression_work) ||
        bool(relation.sparse_indices) != bool(relation.sparse_count) ||
        relation.sparse_count >= UINT32_MAX || relation.sparse_count > (size_t{1} << variables) ||
        (!relation.sparse_count && (relation.sparse_linear || relation.binary_support)) ||
        (relation.binary_support && !schedule.compressed) ||
        (!relation.linear_weight && relation.linear_weight_live) ||
        relation.linear_weight_live > (size_t{1} << variables) ||
        relation.trace.norm_coefficients || relation.trace.norm_lanes ||
        (relation.trace.sources && relation.trace.coefficient_bits != schedule.coefficient_bits))
        return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) FoldPrefixPlan{};
    if (!plan) return cudaErrorMemoryAllocation;
    cudaGraph_t first_graph = nullptr, second_graph = nullptr, third_graph = nullptr, combined = nullptr;
    auto status = build_stage1_child(&plan->first, first_schedule, source, first, &first_graph);
    if (status == cudaSuccess) status = allocate(plan->state);

    NormShape norm{};
    const size_t width = size_t{1} << schedule.coefficient_bits;
    if (status == cudaSuccess && physical) status = norm_shape(first_schedule.physical, width, norm);
    auto trace = relation.trace;
    if (physical && norm.factored) {
        const size_t norm_lanes = norm.live / width;
        if (norm_lanes > UINT32_MAX || (trace.sources && norm_lanes > trace.live_lanes))
            norm.factored = false;
    }
    if (physical && norm.factored && !trace.sources) {
        trace.live_lanes = unsigned(norm.live / width);
        trace.coefficient_bits = schedule.coefficient_bits;
    }
    if (status == cudaSuccess && (physical || relation.binary_support))
        status = allocate(plan->tables, max_windows * window_size);

    if (status == cudaSuccess && relation.sparse_count) {
        status = allocate(plan->sparse, relation.sparse_count);
        if (status == cudaSuccess && relation.binary_support) {
            status = allocate(plan->indices, relation.sparse_count);
            if (status == cudaSuccess)
                status = cudaMemcpy(plan->indices, relation.sparse_indices,
                                    relation.sparse_count * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }
    }
    const Ext* linear = relation.linear_weight;
    size_t linear_live = relation.linear_weight_live;
    if (status == cudaSuccess && physical) {
        if (norm.factored) {
            status = allocate(plan->norm_coefficients, width);
            if (status == cudaSuccess) status = allocate(plan->norm_lanes, trace.live_lanes);
            trace.norm_coefficients = plan->norm_coefficients;
            trace.norm_lanes = plan->norm_lanes;
        } else {
            if (linear && !linear_live) linear_live = size_t{1} << variables;
            linear_live = std::max(linear_live, norm.live);
            status = allocate(plan->dense, linear_live);
            linear = plan->dense;
        }
    }
    int grind_blocks = 0;
    const auto largest_work = std::max({schedule.l2_virtual_work, schedule.compression_work, schedule.batch_work});
    if (status == cudaSuccess && largest_work > single_block_grind_bits) {
        int device, sms;
        status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess) {
            grind_blocks = 4 * sms;
            status = allocate(plan->grind);
        }
    }
    if (status == cudaSuccess) {
        auto* state = plan->state;
        const Stage2Input input{reinterpret_cast<const uint8_t*>(&source->digits), linear, first->point,
            &state->transcript, &state->claim, &state->gamma, first_schedule.live_digits,
            first_schedule.digit_bits, variables, relation.coefficients, relation.lanes,
            relation.coefficients ? schedule.coefficient_bits : 0, 1, relation.sparse_indices,
            plan->sparse, relation.sparse_count, trace, linear_live};
        const Stage2Output output{second->rounds, second->point, &second->witness_evaluation,
            &second->final_claim, &second->transcript, &state->sumcheck_ok};
        status = prepare_stage2(&plan->second, input, output);
        cudaStream_t stream = nullptr;
        if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (status == cudaSuccess)
            status = capture_second(*plan, first_schedule, schedule, relation, first, second,
                                    input, output, norm, grind_blocks, stream, &second_graph);
        if (stream) cudaStreamDestroy(stream);
    }
    if (status == cudaSuccess && setup)
        status = build_stage3_child(&plan->third, *setup, variables, second, third, &third_graph);
    if (status == cudaSuccess) status = cudaGraphCreate(&combined, 0);
    cudaGraphNode_t previous{};
    const auto mark = [&](cudaEvent_t event) {
        if (status != cudaSuccess) return;
        cudaGraphNode_t node{};
        status = cudaGraphAddEventRecordNode(&node, combined, previous ? &previous : nullptr,
                                             previous ? 1 : 0, event);
        previous = node;
    };
    const auto append = [&](cudaGraph_t child) {
        if (status != cudaSuccess) return;
        cudaGraphNode_t node{};
        status = cudaGraphAddChildGraphNode(&node, combined, previous ? &previous : nullptr,
                                            previous ? 1 : 0, child);
        previous = node;
    };
    if (events) mark(events->begin);
    if (timing) mark_opening_time(status, combined, previous, &timing->begin);
    append(first_graph);
    if (events) mark(events->after_first);
    if (timing) mark_opening_time(status, combined, previous, &timing->first);
    append(second_graph);
    if (events) mark(events->after_second);
    if (timing) mark_opening_time(status, combined, previous, &timing->second);
    if (third_graph) {
        append(third_graph);
        if (events) mark(events->after_third);
        if (timing) mark_opening_time(status, combined, previous, &timing->third);
    }
    if (status == cudaSuccess && !child) status = cudaGraphInstantiate(&plan->graph, combined, 0);
    if (status == cudaSuccess && child) {
        *child = combined;
        combined = nullptr;
    }
    if (combined) cudaGraphDestroy(combined);
    if (first_graph) cudaGraphDestroy(first_graph);
    if (second_graph) cudaGraphDestroy(second_graph);
    if (third_graph) cudaGraphDestroy(third_graph);
    if (status == cudaSuccess) *result = plan;
    else free_fold_prefix(plan);
    return status;
}

cudaError_t build_fold_prefix(FoldPrefixPlan** result, Stage1Schedule first, Stage2Schedule second,
                             const Stage1Source* source, Stage2Relation relation, Stage1Records* first_records,
                             Stage2Records* second_records, const Stage3Setup* setup, Stage3Records* third,
                             const FoldPrefixEvents* events) {
    return prepare_fold_prefix(result, first, second, source, relation, first_records, second_records,
                               setup, third, events, nullptr, nullptr);
}

cudaError_t build_fold_prefix_child(FoldPrefixPlan** result, Stage1Schedule first, Stage2Schedule second,
                                    const Stage1Source* source, Stage2Relation relation, Stage1Records* first_records,
                                    Stage2Records* second_records, const Stage3Setup* setup, Stage3Records* third,
                                    cudaGraph_t* graph, FoldPrefixTiming* timing) {
    if (!graph) return cudaErrorInvalidValue;
    *graph = nullptr;
    return prepare_fold_prefix(result, first, second, source, relation, first_records, second_records,
                               setup, third, nullptr, graph, timing);
}

cudaError_t launch_fold_prefix(const FoldPrefixPlan* plan, cudaStream_t stream) {
    return plan && plan->graph ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
