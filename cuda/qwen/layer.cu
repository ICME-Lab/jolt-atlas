#include "layer.cuh"
#include "opening_graph.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <new>

namespace qwen_cuda {
namespace {

__global__ void draw(Draw step, unsigned candidates) {
    akita_cuda::DuplexWarp channel(*step.transcript);
    const bool valid = akita_cuda::draw_extensions(channel, step.point, step.count, candidates);
    if (!threadIdx.x && !valid) atomicAnd(step.valid, 0u);
    channel.store(*step.transcript);
}

__global__ void send(Send step) {
    akita_cuda::DuplexWarp channel(*step.transcript);
    const unsigned lane = threadIdx.x;
    for (size_t first = 0; first < step.count; first += 16) {
        const unsigned count = unsigned(min(size_t{16}, step.count - first));
        const Ext v = lane / 2 < count ? step.values[first + lane / 2] : Ext{};
        channel.absorb_words(lane & 1 ? v.c1 : v.c0, count * 2);
        if (lane < count) akita_cuda::encode_extension(step.proof + (first + lane) * 16, step.values[first + lane]);
    }
    channel.store(*step.transcript);
}

__global__ void reset(unsigned* valid) { *valid = 1; }

size_t step_bytes(const Reduction<AttentionClaim, AttentionClaimOutput>& r) {
    return attention_claim_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<ScoreClaim, ScoreClaimOutput>& r) { return score_claim_workspace_bytes(r.input); }

size_t step_bytes(Draw) { return 0; }
size_t step_bytes(Send) { return 0; }
size_t step_bytes(const Reduction<ProductInput, ProductOutput>& r) { return product_workspace_bytes(r.input); }
size_t step_bytes(const Reduction<LookupInput, LookupOutput>& r) { return lookup_workspace_bytes(r.input); }
size_t step_bytes(const Reduction<SelectorInput, SelectorOutput>& r) { return selector_workspace_bytes(r.input); }

cudaError_t record(Draw step, void*, size_t, cudaStream_t stream) {
    return record_challenges(step, stream);
}

cudaError_t record(Send step, void*, size_t, cudaStream_t stream) {
    if (!step.transcript || !step.values || !step.proof || !step.count) return cudaErrorInvalidValue;
    send<<<1, 32, 0, stream>>>(step);
    return cudaPeekAtLastError();
}

cudaError_t record(const Reduction<ProductInput, ProductOutput>& r, void* work, size_t bytes, cudaStream_t stream) {
    return record_product(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<LookupInput, LookupOutput>& r, void* work, size_t bytes, cudaStream_t stream) {
    return record_lookup(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<SelectorInput, SelectorOutput>& r, void* work, size_t bytes, cudaStream_t stream) {
    return record_selector(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<AttentionClaim, AttentionClaimOutput>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_attention_claim(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<ScoreClaim, ScoreClaimOutput>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_score_claim(r.input, r.output, work, bytes, stream);
}

size_t input_bytes(akita_cuda::CommitmentWorkspace w) {
    return (w.input_words * sizeof(uint32_t) + 255) & ~size_t{255};
}

cudaError_t record_model(const LayerInput& in, void* work, size_t bytes, cudaStream_t stream) {
    reset<<<1, 1, 0, stream>>>(in.trace.valid);
    const auto forward = record_forward(in.blas, stream, in.shape, in.forward, in.trace, *in.digits, work, bytes);
    if (forward != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    auto commitment = in.commitment_work;
    if (!commitment.inputs && !commitment.products) {
        commitment = layer_commitment_workspace(in.commitments);
        const size_t offset = input_bytes(commitment);
        commitment.inputs = static_cast<uint32_t*>(work);
        commitment.products = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(work) + offset);
    }
    for (unsigned i = 0; i < in.fresh_count; ++i) {
        const auto status = record_layer_commitment(in.commitments, in.fresh_groups[i], commitment, stream);
        if (status != cudaSuccess) return status;
    }
    const auto statement = in.statement;
    auto status = cudaMemcpyAsync(statement.transcript, statement.initial, sizeof(akita_cuda::Duplex),
                                  cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return status;
    status = record_statement(statement.transcript, statement.words, statement.count,
                              statement.digests, statement.digest_count, stream);
    if (status != cudaSuccess) return status;
    for (unsigned i = 0; i < in.step_count; ++i) {
        status = std::visit([&](const auto& step) { return record(step, work, bytes, stream); }, in.steps[i]);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

} // namespace

cudaError_t record_challenges(Draw step, cudaStream_t stream) {
    // Jolt's largest challenge message is 2^24 bytes.
    constexpr unsigned max_words = (1u << 24) / sizeof(uint64_t);
    if (!step.transcript || !step.valid || step.count > max_words / 2 ||
        (step.count && !step.point)) return cudaErrorInvalidValue;
    if (!step.count) return cudaSuccess;
    const unsigned words = akita_cuda::pooled_extension_words(step.count);
    if (words > max_words) return cudaErrorInvalidValue;
    draw<<<1, 32, 0, stream>>>(step, words);
    return cudaPeekAtLastError();
}


struct LayerPlan {
    cudaGraphExec_t model;
    const akita_cuda::AkitaOpeningPlan* opening;
};

size_t layer_workspace_bytes(const LayerInput& in) {
    size_t peak = forward_workspace_bytes(in.shape);
    if (!peak || (in.step_count && !in.steps)) return 0;
    if (in.fresh_count && !in.commitment_work.inputs && !in.commitment_work.products) {
        const auto work = layer_commitment_workspace(in.commitments);
        peak = std::max(peak, input_bytes(work) + work.product_words * sizeof(uint32_t));
    }
    for (unsigned i = 0; i < in.step_count; ++i)
        peak = std::max(peak, std::visit([](const auto& step) { return step_bytes(step); }, in.steps[i]));
    return peak;
}

cudaError_t prepare_layer(LayerPlan** result, const LayerInput& in, void* work, size_t bytes, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    const size_t need = layer_workspace_bytes(in);
    if (!need || !work || bytes < need || !in.blas || !in.digits || !in.opening || !in.trace.valid ||
        !in.statement.initial || !in.statement.transcript || in.statement.initial == in.statement.transcript ||
        !in.commitments || (in.fresh_count && !in.fresh_groups)) return cudaErrorInvalidValue;
    const auto* opening = akita_cuda::opening_graph(in.opening);
    if (!opening) return cudaErrorInvalidValue;
    if (cublasSetStream(in.blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(in.blas, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    status = record_model(in, work, bytes, stream);
    cudaGraph_t capture{};
    const auto ended = cudaStreamEndCapture(stream, &capture);
    cudaGraphExec_t executable{};
    if (status == cudaSuccess) status = ended;
    if (status == cudaSuccess) status = cudaGraphInstantiate(&executable, capture, 0);
    if (capture) cudaGraphDestroy(capture);
    if (status != cudaSuccess) return status;
    auto* plan = new (std::nothrow) LayerPlan{executable, opening};
    if (!plan) {
        cudaGraphExecDestroy(executable);
        return cudaErrorMemoryAllocation;
    }
    *result = plan;
    return cudaSuccess;
}

cudaError_t launch_layer(const LayerPlan* layer, cudaStream_t stream) {
    if (!layer) return cudaErrorInvalidValue;
    const auto status = cudaGraphLaunch(layer->model, stream);
    return status == cudaSuccess ? akita_cuda::launch_opening_graph(layer->opening, stream) : status;
}

void free_layer(LayerPlan* layer) {
    if (!layer) return;
    cudaGraphExecDestroy(layer->model);
    delete layer;
}

} // namespace qwen_cuda
