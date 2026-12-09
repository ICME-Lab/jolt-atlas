#include "recursive_fold.cuh"

#include <new>

namespace akita_cuda {
namespace {

__global__ void begin(cudaGraphConditionalHandle condition, const unsigned* prior_success, RecursiveFoldOutput output) {
    output.binding->success = 0;
    output.binding->proof_bytes = 0;
    output.first->success = 0;
    output.first->proof_size = 0;
    output.second->success = 0;
    output.second->proof_size = 0;
    if (output.third) {
        output.third->success = 0;
        output.third->proof_size = 0;
    }
    cudaGraphSetConditional(condition, !prior_success || *prior_success);
}

__global__ void admit(cudaGraphConditionalHandle condition, const unsigned* success) {
    cudaGraphSetConditional(condition, *success != 0);
}

cudaError_t append_if(cudaGraph_t graph, cudaGraphNode_t before, cudaGraphConditionalHandle handle,
                      cudaGraphNode_t* node, cudaGraph_t* body) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    const auto status = cudaGraphAddNode(node, graph, &before, nullptr, 1, &params);
    if (status == cudaSuccess) *body = params.conditional.phGraph_out[0];
    return status;
}

cudaError_t append_admit(cudaGraph_t graph, cudaGraphNode_t before, cudaGraphConditionalHandle handle,
                         const unsigned* success) {
    void* args[] = {&handle, &success};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(admit);
    params.gridDim = params.blockDim = 1;
    params.kernelParams = args;
    cudaGraphNode_t node{};
    return cudaGraphAddKernelNode(&node, graph, &before, 1, &params);
}

} // namespace

struct RecursiveFoldPlan {
    cudaGraphExec_t graph{};
    FoldPrefixPlan* prefix{};
    uint8_t* packed{};
    bool owned_packed{};
    unsigned* packed_ok{};
    Ext* powers{}, *partials{}, *claim{};
};

cudaError_t append_recursive_fold(RecursiveFoldPlan** result, cudaGraph_t graph, cudaGraphNode_t before,
                                   cudaGraphNode_t* after, RecursiveFoldInput input, RecursiveFoldOutput output,
                                   RecursiveFoldTiming* timing) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    const auto binding = witness_binding_schedule(input.binding);
    if (input.reduced && input.lifted_relation) return cudaErrorInvalidValue;
    if (!graph || !after || !input.witness || !input.binding || !input.transcript || (bool(input.rhs) != bool(input.rhs_coefficients)) || !input.rhs_rows ||
        !output.binding_proof || !output.binding || !output.first || !output.second ||
        (input.product_count && !input.products) ||
        (input.inner_count && !input.inner_products) ||
        (input.packing_count && (!input.packing_products || !input.prior_success)) ||
        bool(input.setup) != bool(output.third) || !binding.tau0_count ||
        binding.tau0_count != input.stage1.variables || input.stage1.live_digits != witness_digits(input.witness) ||
        input.stage1.digit_bits != witness_digit_bits(input.witness) ||
        input.stage1.digit_bits != witness_binding_digit_bits(input.binding) ||
        !input.rhs_row_count || input.rhs_row_count > INT32_MAX || !input.rhs_max_width || input.rhs_max_width > 2048 ||
        output.binding_capacity < witness_binding_capacity(input.binding) ||
        (output.next_witness && output.next_witness_capacity < witness_bytes(input.witness)))
        return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) RecursiveFoldPlan;
    if (!plan) return cudaErrorMemoryAllocation;
    const size_t bytes = witness_bytes(input.witness);
    plan->packed = output.next_witness;
    plan->owned_packed = !plan->packed;
    auto status = plan->owned_packed ? cudaMalloc(&plan->packed, bytes) : cudaSuccess;
    if (status == cudaSuccess) status = cudaMalloc(&plan->packed_ok, sizeof(unsigned));
    if (status == cudaSuccess) status = cudaMalloc(&plan->powers, input.rhs_max_width * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->partials, input.rhs_row_count * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->claim, sizeof(Ext));

    cudaGraph_t prefix{}, witness_graph{}, binding_graph{};
    cudaStream_t stream = nullptr;
    input.relation.relation_claim = plan->claim;
    if (input.reduced) bind_reduced_relation(input.reduced, input.relation);
    if (input.lifted_relation) bind_lifted_relation(input.lifted_relation, input.relation);
    if (status == cudaSuccess) status = build_fold_prefix_child(
        &plan->prefix, input.stage1, input.stage2, &output.binding->source, input.relation,
        output.first, output.second, input.setup, output.third, &prefix, timing ? &timing->prefix : nullptr);
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        for (unsigned i = 0; status == cudaSuccess && i < input.packing_count; ++i) {
            const auto& product = input.packing_products[i];
            status = record_packing_fold(product.plan, product.terms, product.weight, input.prior_success,
                product.reduced, product.quotient, stream);
        }
        for (unsigned i = 0; status == cudaSuccess && i < input.inner_count; ++i) {
            const auto& product = input.inner_products[i];
            status = record_inner_quotient(product.plan, product.image, product.terms, product.response,
                                            product.quotient, stream);
        }
        for (unsigned i = 0; status == cudaSuccess && i < input.product_count; ++i) {
            const auto& product = input.products[i];
            status = record_ring_product(product.plan, product.centered, product.result, stream, product.negacyclic);
        }
        if (status == cudaSuccess)
            status = record_witness(input.witness, plan->packed, bytes, plan->packed_ok, stream);
        const auto end = cudaStreamEndCapture(stream, &witness_graph);
        if (status == cudaSuccess) status = end;
    }
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        status = record_witness_binding(input.binding, plan->packed,
            input.stage1.live_digits, input.transcript, output.binding_proof,
            output.binding_capacity, output.binding, stream, timing ? &timing->commitment : nullptr);
        if (timing) record_opening_time(status, stream, &timing->challenges);
        if (status == cudaSuccess) status = record_ring_rhs_claim(output.binding, binding.tau1_count,
            input.rhs, input.rhs_coefficients, input.rhs_rows, input.rhs_row_count,
            input.rhs_max_width, plan->powers, plan->partials, plan->claim, stream);
        if (status == cudaSuccess && input.reduced)
            status = record_reduced_relation(input.reduced, output.binding, stream);
        if (status == cudaSuccess && input.weight_plan)
            status = record_ring_weights(input.weight_plan, output.binding, stream);
        if (status == cudaSuccess && input.lifted_relation)
            status = record_lifted_relation(input.lifted_relation, output.binding, stream);
        const auto end = cudaStreamEndCapture(stream, &binding_graph);
        if (status == cudaSuccess) status = end;
    }
    if (stream) cudaStreamDestroy(stream);

    cudaGraphNode_t start{}, request_node{}, witness_node{}, commitment_node{}, bind_node{}, prefix_node{};
    cudaGraph_t witness_body{}, commitment_body{}, prefix_body{};
    cudaGraphConditionalHandle request{}, packed{}, bound{};
    if (status == cudaSuccess) status = cudaGraphConditionalHandleCreate(&request, graph, 0, cudaGraphCondAssignDefault);
    if (status == cudaSuccess) status = cudaGraphConditionalHandleCreate(&packed, graph, 0, cudaGraphCondAssignDefault);
    if (status == cudaSuccess) status = cudaGraphConditionalHandleCreate(&bound, graph, 0, cudaGraphCondAssignDefault);
    void* start_args[] = {&request, &input.prior_success, &output};
    cudaKernelNodeParams start_node{};
    start_node.func = reinterpret_cast<void*>(begin);
    start_node.gridDim = start_node.blockDim = 1;
    start_node.kernelParams = start_args;
    if (status == cudaSuccess) status = cudaGraphAddKernelNode(&start, graph, before ? &before : nullptr, before ? 1 : 0, &start_node);
    if (status == cudaSuccess) status = append_if(graph, start, request, &request_node, &witness_body);
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&witness_node, witness_body, nullptr, 0, witness_graph);
    if (status == cudaSuccess) status = append_admit(witness_body, witness_node, packed, plan->packed_ok);
    if (timing) mark_opening_time(status, graph, request_node, &timing->witness);
    if (status == cudaSuccess) status = append_if(graph, request_node, packed, &commitment_node, &commitment_body);
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&bind_node, commitment_body, nullptr, 0, binding_graph);
    if (status == cudaSuccess) status = append_admit(commitment_body, bind_node, bound, &output.binding->success);
    if (timing) mark_opening_time(status, graph, commitment_node, &timing->binding);
    if (status == cudaSuccess) status = append_if(graph, commitment_node, bound, after, &prefix_body);
    if (status == cudaSuccess) status = cudaGraphAddChildGraphNode(&prefix_node, prefix_body, nullptr, 0, prefix);
    if (witness_graph) cudaGraphDestroy(witness_graph);
    if (binding_graph) cudaGraphDestroy(binding_graph);
    if (prefix) cudaGraphDestroy(prefix);
    if (status == cudaSuccess) *result = plan;
    else free_recursive_fold(plan);
    return status;
}

cudaError_t build_recursive_fold(RecursiveFoldPlan** out, RecursiveFoldInput input, RecursiveFoldOutput output) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    cudaGraph_t graph{};
    cudaGraphNode_t last{};
    auto status = cudaGraphCreate(&graph, 0);
    if (status == cudaSuccess) status = append_recursive_fold(out, graph, nullptr, &last, input, output);
    if (status == cudaSuccess) status = cudaGraphInstantiate(&(*out)->graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (status != cudaSuccess) {
        free_recursive_fold(*out);
        *out = nullptr;
    }
    return status;
}

cudaError_t launch_recursive_fold(const RecursiveFoldPlan* plan, cudaStream_t stream) {
    return plan && plan->graph ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

const uint8_t* recursive_witness(const RecursiveFoldPlan* plan) {
    return plan ? plan->packed : nullptr;
}

void free_recursive_fold(RecursiveFoldPlan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    if (plan->prefix) free_fold_prefix(plan->prefix);
    if (plan->owned_packed) cudaFree(plan->packed);
    if (plan->packed_ok) cudaFree(plan->packed_ok);
    if (plan->powers) cudaFree(plan->powers);
    if (plan->partials) cudaFree(plan->partials);
    if (plan->claim) cudaFree(plan->claim);
    delete plan;
}

} // namespace akita_cuda
