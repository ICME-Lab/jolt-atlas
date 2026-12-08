#include "sumcheck.cuh"

#include <array>

namespace akita_cuda {

// Each invocation copies only the compact inputs it needs. The packed witness
// allocation can be used by every Stage 1 substage and Stage 2 of a fold.
struct Device {
    std::array<void*, 16> allocations{};
    unsigned len = 0;
    cudaError_t status = cudaSuccess;

    ~Device() {
        for (unsigned i = 0; i < len; ++i) cudaFree(allocations[i]);
    }

    template <typename T>
    T* allocate(size_t count) {
        if (!count || status != cudaSuccess) return nullptr;
        if (len == allocations.size()) {
            status = cudaErrorMemoryAllocation;
            return nullptr;
        }
        status = cudaMalloc(&allocations[len], count * sizeof(T));
        if (status != cudaSuccess) return nullptr;
        return static_cast<T*>(allocations[len++]);
    }

    template <typename T>
    const T* copy(const T* host, size_t count) {
        if (!host) return nullptr;
        T* device = allocate<T>(count);
        if (device) status = cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice);
        return device;
    }
};

struct HostResult {
    Ext coefficients[32][5];
    Ext challenges[32];
    Ext terminal[8];
    Ext claim;
    Ext norm;
    Duplex checkpoint;
    unsigned success;
};

static_assert(sizeof(Ext) == 16 && sizeof(Duplex) == 208);
static_assert(sizeof(Stage1TreeInput) == 120 && sizeof(Stage2Input) == 152);
static_assert(sizeof(HostResult) == 3456 && offsetof(HostResult, checkpoint) == 3232);

struct Output {
    union {
        RangeRound range[32];
        NormRound norm[32];
        Round relation[32];
    } messages;
    Ext challenges[32];
    Ext terminal[8];
    Ext claim;
    Ext norm;
    Duplex checkpoint;
    unsigned success;
};

static cudaError_t copy_result(HostResult* result, const Output* device, unsigned rounds,
                               unsigned degree, bool norm, bool stage2, unsigned terminal_count) {
    Output host{};
    const cudaError_t status = cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) return status;
    *result = {};
    result->success = host.success;
    if (!host.success) return cudaSuccess;
    for (unsigned i = 0; i < rounds; ++i) {
        if (stage2) {
            auto row = host.messages.relation[i];
            result->coefficients[i][0] = row.constant;
            result->coefficients[i][1] = row.quadratic;
            result->coefficients[i][2] = row.cubic;
        } else {
            for (unsigned j = 0; j < degree; ++j) {
                result->coefficients[i][j] = norm ? host.messages.norm[i].terms[j] : host.messages.range[i].terms[j];
            }
        }
        result->challenges[i] = host.challenges[i];
    }
    for (unsigned i = 0; i < terminal_count; ++i) result->terminal[i] = host.terminal[i];
    if (norm) result->norm = host.norm;
    result->claim = host.claim;
    result->checkpoint = host.checkpoint;
    return cudaSuccess;
}

extern "C" unsigned akita_cuda_upload_witness(const uint8_t* input, size_t bytes, void** device) {
    *device = nullptr;
    if (!bytes) return cudaSuccess;
    if (!input) return cudaErrorInvalidValue;
    auto status = cudaMalloc(device, bytes);
    if (status == cudaSuccess) {
        status = cudaMemcpy(*device, input, bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            cudaFree(*device);
            *device = nullptr;
        }
    }
    return status;
}

extern "C" void akita_cuda_free_witness(void* device) {
    if (device) cudaFree(device);
}

extern "C" unsigned akita_cuda_stage1(const Stage1TreeInput* host, HostResult* result) {
    Stage1TreeInput in = *host;
    auto& witness = in.witness;
    if (!witness.variables || witness.variables > 32) return cudaErrorInvalidValue;
    Device memory;
    witness.equality_point = memory.copy(witness.equality_point, witness.variables);
    witness.transcript = memory.copy(witness.transcript, 1);
    const bool direct = !in.leaf_polynomial && !in.arity;
    const bool norm = in.norm_response != nullptr;
    const unsigned degree = norm ? 5 : (in.arity ? in.arity : (witness.basis == 4 ? 2 : 4));
    if (!direct) {
        in.claim = memory.copy(in.claim, 1);
        if (in.arity) {
            in.class_nodes = memory.copy(in.class_nodes, witness.basis / 2 * in.lanes);
            in.parent_weights = memory.copy(in.parent_weights, in.lanes / in.arity);
        } else {
            in.leaf_polynomial = memory.copy(in.leaf_polynomial, (witness.basis == 4 ? 2 : 4) + 1);
        }
        if (norm) {
            in.norm_response = memory.copy(in.norm_response, in.norm_response_len);
            in.norm_range_claim = memory.copy(in.norm_range_claim, 1);
            in.norm_merge = memory.copy(in.norm_merge, 1);
        }
    }
    auto* out = memory.allocate<Output>(1);
    if (memory.status != cudaSuccess) return memory.status;
    if (direct) {
        Stage1Plan* graph = nullptr;
        auto status = build_stage1(&graph, witness, {out->messages.range, out->challenges, out->terminal,
            &out->claim, &out->checkpoint, &out->success});
        if (status == cudaSuccess) status = launch_stage1(graph, nullptr);
        if (status == cudaSuccess) status = copy_result(result, out, witness.variables, degree, false, false, 1);
        free_stage1(graph);
        return status;
    }
    Stage1TreePlan* graph = nullptr;
    auto status = build_stage1_tree(&graph, in, {out->messages.range, out->challenges, out->terminal,
        &out->claim, &out->checkpoint, &out->success, norm ? out->messages.norm : nullptr, norm ? &out->norm : nullptr});
    if (status == cudaSuccess) status = launch_stage1_tree(graph, nullptr);
    if (status == cudaSuccess) status = copy_result(result, out, witness.variables, degree, norm, false, in.lanes);
    free_stage1_tree(graph);
    return status;
}

extern "C" unsigned akita_cuda_stage2(const Stage2Input* host, size_t trace_terms, HostResult* result) {
    Stage2Input in = *host;
    if (!in.variables || in.variables > 32 || in.coefficient_bits > in.variables ||
        in.trace.coefficient_bits > in.variables) return cudaErrorInvalidValue;
    Device memory;
    in.linear_weight = memory.copy(in.linear_weight, size_t{1} << in.variables);
    in.equality_point = memory.copy(in.equality_point, in.variables);
    in.transcript = memory.copy(in.transcript, 1);
    in.input_claim = memory.copy(in.input_claim, 1);
    in.gamma = memory.copy(in.gamma, 1);
    in.coefficients = memory.copy(in.coefficients, size_t{1} << in.coefficient_bits);
    in.lanes = memory.copy(in.lanes, size_t{1} << (in.variables - in.coefficient_bits));
    in.sparse_weights = memory.copy(in.sparse_weights, in.sparse_count);
    in.trace.sources = memory.copy(in.trace.sources, size_t(in.trace.source_lanes) << in.trace.coefficient_bits);
    in.trace.offsets = memory.copy(in.trace.offsets, size_t(in.trace.live_lanes) + 1);
    in.trace.terms = memory.copy(in.trace.terms, trace_terms);
    auto* out = memory.allocate<Output>(1);
    if (memory.status != cudaSuccess) return memory.status;
    Stage2Plan* graph = nullptr;
    auto status = build_stage2(&graph, in, {out->messages.relation, out->challenges, out->terminal,
        &out->claim, &out->checkpoint, &out->success});
    if (status == cudaSuccess) status = launch_stage2(graph, nullptr);
    if (status == cudaSuccess) status = copy_result(result, out, in.variables, 3, false, true, 1);
    free_stage2(graph);
    return status;
}

}  // namespace akita_cuda
