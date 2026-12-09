#include "opening_graph.cuh"
#include "duplex.cuh"
#include "opening_kernels.cuh"
#include "proof_wire.cuh"

#include <memory>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

struct PayloadRecords {
    Duplex transcript;
    unsigned success, row_proof_size;
    uint64_t row_nonce;
};

__global__ void admit_material(cudaGraphConditionalHandle handle, const unsigned* preceding_ok,
                               const unsigned* prepared_ok) {
    cudaGraphSetConditional(handle, (!preceding_ok || *preceding_ok) && (!prepared_ok || *prepared_ok));
}

__global__ void publish(const Duplex* source, const unsigned* preceding_ok, const unsigned* prepared_ok,
                        const uint64_t* fields, size_t count, PayloadRecords* output) {
    const bool ok = (!preceding_ok || *preceding_ok) && (!prepared_ok || *prepared_ok)
        && source->absorb <= 17 && source->squeeze <= 17;
    if (!threadIdx.x) {
        output->success = ok;
        output->row_proof_size = 0;
    }
    if (!ok) return;
    DuplexWarp transcript(*source);
    for (size_t at = 0; at < count; at += 32) {
        const unsigned take = unsigned(min(size_t{32}, count - at));
        const uint64_t word = threadIdx.x < take ? fields[at + threadIdx.x] : 0;
        transcript.absorb_words(word, take);
    }
    transcript.store(output->transcript);
}

__global__ void row_batch(PayloadRecords* state, Ext* coefficients, unsigned count, unsigned candidates,
                          bool has_work, uint8_t* proof) {
    if (!state->success) return;
    if (count == 1) {
        if (!threadIdx.x) coefficients[0] = {1, 0};
        return;
    }
    const unsigned length = has_work ? encode_nonce(proof, 0, state->row_nonce) : 0;
    auto transcript = DuplexWarp(state->transcript);
    const bool success = draw_extensions(transcript, coefficients, count, candidates);
    transcript.store(state->transcript);
    if (!threadIdx.x) {
        state->success = success;
        state->row_proof_size = length;
    }
}

struct Level {
    PayloadRecords* payload{};
    FoldSearchRecords* search_output{};
    uint8_t* nonces{}, *row_proof{};
    GrindWork* row_grind{};
    FoldSearchPlan* search{};
    RecursiveFoldPlan* fold{};
    RecursiveFoldOutput output{};
};

} // namespace

struct AkitaOpeningPlan {
    cudaGraphExec_t graph{};
    std::vector<Level> levels;
    TerminalOpeningPlan* terminal{};
    OpeningWirePlan* wire{};
    uint8_t* proof{};
    OpeningWireRecords* records{};
    OpeningLevelTiming* timing{};
    OpeningTailTiming* tail_timing{};
};

namespace {

cudaError_t append_level(Level& plan, OpeningLevel level, const Duplex* transcript, const unsigned* preceding_ok,
                         cudaGraph_t graph, cudaGraphNode_t& previous, std::vector<OpeningFragment>& fragments,
                         OpeningLevelTiming* timing) {
    if (level.transcript) transcript = level.transcript;
    if (!transcript || !level.opening_payload || !level.payload_fields || level.payload_fields > SIZE_MAX / 8
        || level.row_count > (1u << 25) || (level.row_count && !level.row_coefficients)
        || !level.grind_blocks || level.row_work > 57 || (level.row_work && level.row_count < 2)
        || (level.preparation_count && !level.preparation_proof) || !level.output.binding
        || !level.output.first || !level.output.second) return cudaErrorInvalidValue;
    auto status = cudaMalloc(&plan.payload, sizeof(PayloadRecords));
    if (status == cudaSuccess) status = cudaMalloc(&plan.search_output, sizeof(FoldSearchRecords));
    if (status == cudaSuccess) status = cudaMalloc(&plan.nonces, 12);
    if (status == cudaSuccess && level.row_work) status = cudaMalloc(&plan.row_proof, 10);
    if (status == cudaSuccess && level.row_work > single_block_grind_bits)
        status = cudaMalloc(&plan.row_grind, sizeof(GrindWork));
    if (timing) mark_opening_time(status, graph, previous, &timing->begin);
    if (status == cudaSuccess && level.preparation) {
        cudaGraphNode_t child{};
        status = cudaGraphAddChildGraphNode(&child, graph, previous ? &previous : nullptr,
            previous ? 1 : 0, level.preparation);
        if (status == cudaSuccess) previous = child;
    }
    if (timing) mark_opening_time(status, graph, previous, &timing->preparation);
    if (status == cudaSuccess && level.opening_material) {
        cudaGraphConditionalHandle handle{};
        status = cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault);
        void* gate_args[] = {&handle, &preceding_ok, &level.preparation_success};
        cudaKernelNodeParams gate{};
        gate.func = reinterpret_cast<void*>(admit_material);
        gate.gridDim = gate.blockDim = 1;
        gate.kernelParams = gate_args;
        cudaGraphNode_t gate_node{}, material_node{};
        if (status == cudaSuccess) status = cudaGraphAddKernelNode(&gate_node, graph,
            previous ? &previous : nullptr, previous ? 1 : 0, &gate);
        cudaGraphNodeParams branch{};
        branch.type = cudaGraphNodeTypeConditional;
        branch.conditional.handle = handle;
        branch.conditional.type = cudaGraphCondTypeIf;
        branch.conditional.size = 1;
        if (status == cudaSuccess) status = cudaGraphAddNode(&material_node, graph, &gate_node, nullptr, 1, &branch);
        if (status == cudaSuccess) {
            cudaGraphNode_t child{};
            status = cudaGraphAddChildGraphNode(&child, branch.conditional.phGraph_out[0], nullptr, 0,
                level.opening_material);
            previous = material_node;
        }
    }
    if (timing) mark_opening_time(status, graph, previous, &timing->commitment);
    cudaGraphNode_t payload{}, search{};
    void* args[] = {&transcript, &preceding_ok, &level.preparation_success, &level.opening_payload,
                    &level.payload_fields, &plan.payload};
    cudaKernelNodeParams kernel{};
    kernel.func = reinterpret_cast<void*>(publish);
    kernel.gridDim = 1;
    kernel.blockDim = 32;
    kernel.kernelParams = args;
    if (status == cudaSuccess) status = cudaGraphAddKernelNode(&payload, graph, previous ? &previous : nullptr,
        previous ? 1 : 0, &kernel);
    cudaGraphNode_t draw = payload;
    if (status == cudaSuccess && level.row_count) {
        cudaGraph_t branch{};
        cudaStream_t stream{};
        status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (status == cudaSuccess) {
            status = record_grind(&plan.payload->transcript, level.row_work, level.grind_blocks, plan.row_grind,
                &plan.payload->row_nonce, &plan.payload->success, stream);
            if (status == cudaSuccess) {
                row_batch<<<1, 32, 0, stream>>>(plan.payload, level.row_coefficients, level.row_count,
                    pooled_extension_words(level.row_count), level.row_work != 0, plan.row_proof);
                status = cudaGetLastError();
            }
            const auto end = cudaStreamEndCapture(stream, &branch);
            if (status == cudaSuccess) status = end;
        }
        if (stream) cudaStreamDestroy(stream);
        if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&draw, graph, &payload, 1, branch);
        if (branch) cudaGraphDestroy(branch);
    }
    if (timing) mark_opening_time(status, graph, draw, &timing->payload);
    if (status == cudaSuccess) status = append_fold_search(&plan.search, graph, draw, &search,
        &plan.payload->transcript, level.fold_work, level.grind_blocks, level.groups, level.group_count,
        plan.search_output, plan.nonces, &plan.payload->success);
    if (status != cudaSuccess) return status;
    if (timing) mark_opening_time(status, graph, search, &timing->search);
    level.fold.transcript = &plan.search_output->transcript;
    level.fold.prior_success = &plan.search_output->success;
    if (status == cudaSuccess) status = append_recursive_fold(&plan.fold, graph, search, &previous,
        level.fold, level.output, timing ? &timing->fold : nullptr);
    if (timing) mark_opening_time(status, graph, previous, &timing->end);
    if (status != cudaSuccess) return status;

    const auto out = level.output;
    plan.output = out;
    if (level.preparation_count)
        fragments.insert(fragments.end(), level.preparation_proof, level.preparation_proof + level.preparation_count);
    fragments.push_back({reinterpret_cast<const uint8_t*>(level.opening_payload), level.payload_fields * 8,
        nullptr, nullptr, &plan.payload->success});
    if (plan.row_proof) fragments.push_back({plan.row_proof, 10, &plan.payload->row_proof_size, nullptr, &plan.payload->success});
    fragments.push_back({plan.nonces, 12, &plan.search_output->proof_size, nullptr, &plan.search_output->success});
    fragments.push_back({out.binding_proof, out.binding_capacity, nullptr, &out.binding->proof_bytes, &out.binding->success});
    fragments.push_back({out.first->proof, stage1_proof_capacity, &out.first->proof_size, nullptr, &out.first->success});
    fragments.push_back({out.second->proof, stage2_proof_capacity, &out.second->proof_size, nullptr, &out.second->success});
    if (out.third) fragments.push_back({out.third->proof, stage3_proof_capacity, &out.third->proof_size, nullptr, &out.third->success});
    return cudaSuccess;
}

} // namespace

cudaError_t build_opening_graph(AkitaOpeningPlan** out, const OpeningLevel* levels, unsigned count,
                                TerminalOpeningInput terminal, cudaStream_t preparation_stream, bool profile) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!levels || !count) return cudaErrorInvalidValue;
    std::unique_ptr<AkitaOpeningPlan, decltype(&free_opening_graph)> plan(new (std::nothrow) AkitaOpeningPlan,
                                                                          free_opening_graph);
    if (!plan) return cudaErrorMemoryAllocation;
    std::vector<OpeningFragment> fragments;
    cudaGraph_t graph{}, wire_graph{};
    cudaGraphNode_t previous{};
    const Duplex* transcript = nullptr;
    const unsigned* success = nullptr;
    auto status = cudaGraphCreate(&graph, 0);
    if (status == cudaSuccess && profile) status = cudaMalloc(&plan->timing, size_t(count) * sizeof(OpeningLevelTiming));
    if (status == cudaSuccess && profile) status = cudaMalloc(&plan->tail_timing, sizeof(OpeningTailTiming));
    if (status == cudaSuccess && profile)
        status = cudaMemsetAsync(plan->timing, 0, size_t(count) * sizeof(OpeningLevelTiming), preparation_stream);
    try {
        if (status == cudaSuccess) plan->levels.resize(count);
        for (unsigned i = 0; status == cudaSuccess && i < count; ++i) {
            const bool final = i + 1 == count;
            if (bool(witness_binding_schedule(levels[i].fold.binding).terminal_tail_fields) != final ||
                (final && levels[i].output.third)) {
                status = cudaErrorInvalidValue;
                break;
            }
            status = append_level(plan->levels[i], levels[i], transcript, success, graph, previous,
                                  fragments, plan->timing ? plan->timing + i : nullptr);
            if (status != cudaSuccess) break;
            const auto records = levels[i].output;
            transcript = records.third ? &records.third->transcript : &records.second->transcript;
            success = records.third ? &records.third->success : &records.second->success;
        }
        if (status == cudaSuccess) {
            const auto& last = levels[count - 1];
            terminal.opening.digits = recursive_witness(plan->levels.back().fold);
            terminal.opening.live_digits = last.fold.stage1.live_digits;
            terminal.opening.digit_bits = last.fold.stage1.digit_bits;
            terminal.opening.variables = last.fold.stage1.variables;
            terminal.opening.point = last.output.second->point;
            terminal.opening.opening = &last.output.second->witness_evaluation;
            terminal.opening.transcript = transcript;
            terminal.opening.prior_success = success;
            cudaGraphNode_t tail{};
            status = append_terminal_opening(&plan->terminal, terminal, graph, previous, &tail, plan->tail_timing);
            if (status == cudaSuccess) {
                previous = tail;
                const auto* parts = terminal_opening_fragments(plan->terminal);
                fragments.insert(fragments.end(), parts, parts + terminal_opening_fragment_count);
            }
        }
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess && fragments.size() > INT32_MAX) status = cudaErrorInvalidValue;
    if (status == cudaSuccess) status = prepare_opening_wire(&plan->wire, fragments.data(),
        unsigned(fragments.size()), preparation_stream);
    const size_t capacity = opening_wire_capacity(plan->wire);
    if (status == cudaSuccess) status = cudaMalloc(&plan->proof, capacity);
    if (status == cudaSuccess) status = cudaMalloc(&plan->records, sizeof(OpeningWireRecords));

    cudaStream_t stream{};
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_opening_wire(plan->wire, plan->proof, capacity, plan->records, stream);
        const auto end = cudaStreamEndCapture(stream, &wire_graph);
        if (status == cudaSuccess) status = end;
    }
    if (stream) cudaStreamDestroy(stream);
    cudaGraphNode_t assemble{};
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&assemble, graph, &previous, 1, wire_graph);
    if (plan->tail_timing) mark_opening_time(status, graph, assemble, &plan->tail_timing->wire);
    if (status == cudaSuccess) status = cudaGraphInstantiate(&plan->graph, graph, 0);
    if (wire_graph) cudaGraphDestroy(wire_graph);
    if (graph) cudaGraphDestroy(graph);
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

cudaError_t launch_opening_graph(const AkitaOpeningPlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

const uint8_t* opening_bytes(const AkitaOpeningPlan* plan) { return plan ? plan->proof : nullptr; }
const OpeningWireRecords* opening_records(const AkitaOpeningPlan* plan) { return plan ? plan->records : nullptr; }
size_t opening_capacity(const AkitaOpeningPlan* plan) { return plan ? opening_wire_capacity(plan->wire) : 0; }

cudaError_t read_opening_level_status(const AkitaOpeningPlan* plan, unsigned i, OpeningLevelStatus& out) {
    if (!plan || i >= plan->levels.size()) return cudaErrorInvalidValue;
    const auto& level = plan->levels[i];
    const auto& proof = level.output;
    out = {};
    out.has_stage3 = proof.third != nullptr;
    auto status = cudaSuccess;
    const auto read = [&](unsigned& value, const unsigned* source) {
        if (status == cudaSuccess) status = cudaMemcpy(&value, source, sizeof(value), cudaMemcpyDeviceToHost);
    };
    read(out.payload, &level.payload->success);
    read(out.fold_search, &level.search_output->success);
    read(out.fold_trials, &level.search_output->trials);
    if (status == cudaSuccess)
        status = cudaMemcpy(&out.fold_search_ns, &level.search_output->search_elapsed_ns,
            sizeof(out.fold_search_ns), cudaMemcpyDeviceToHost);
    read(out.binding, &proof.binding->success);
    read(out.stage1, &proof.first->success);
    read(out.stage2, &proof.second->success);
    if (out.has_stage3) read(out.stage3, &proof.third->success);
    return status;
}

cudaError_t read_opening_timing(const AkitaOpeningPlan* plan, OpeningLevelTiming* levels,
                                unsigned count, OpeningTailTiming& tail) {
    if (!plan || !plan->timing || !levels || count != plan->levels.size()) return cudaErrorInvalidValue;
    const auto status = cudaMemcpy(levels, plan->timing, size_t(count) * sizeof(*levels), cudaMemcpyDeviceToHost);
    return status == cudaSuccess
        ? cudaMemcpy(&tail, plan->tail_timing, sizeof(tail), cudaMemcpyDeviceToHost) : status;
}

void free_opening_graph(AkitaOpeningPlan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    free_opening_wire(plan->wire);
    free_terminal_opening(plan->terminal);
    for (const auto& level : plan->levels) {
        free_recursive_fold(level.fold);
        free_fold_search(level.search);
        cudaFree(level.payload);
        cudaFree(level.search_output);
        cudaFree(level.nonces);
        cudaFree(level.row_proof);
        cudaFree(level.row_grind);
    }
    cudaFree(plan->proof);
    cudaFree(plan->records);
    cudaFree(plan->timing);
    cudaFree(plan->tail_timing);
    delete plan;
}

} // namespace akita_cuda
