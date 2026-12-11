#include "layer.cuh"
#include "opening_graph.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <new>
#include <vector>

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

__global__ void opening_session(LayerProof proof, size_t before, size_t after,
                                bool first, bool last) {
    constexpr char domain[] = "atlas/forward-segment/akita/v1";
    constexpr size_t prefix = sizeof(domain) - 1;
    const unsigned lane = threadIdx.x;
    akita_cuda::DuplexWarp channel;
    const size_t session_size = prefix + proof.reduction_bytes;
    if (first) {
        channel.absorb_words(lane < 4 ? proof.standalone_session_id[lane] : 0, 4);
        channel.absorb_words(!lane ? session_size : 0, 1);
    } else {
        channel = akita_cuda::DuplexWarp(*proof.opening_session);
    }
    const size_t begin = first ? 0 : (prefix + before) / 8;
    const size_t end = (prefix + after + (last ? 7 : 0)) / 8;
    for (size_t i = begin; i < end; i += 32) {
        const unsigned count = unsigned(min(size_t{32}, end - i));
        uint64_t word = 0;
        if (lane < count) for (unsigned j = 0; j < 8; ++j) {
            const size_t at = (i + lane) * 8 + j;
            if (at < session_size) {
                const uint8_t byte = at < prefix ? uint8_t(domain[at]) : proof.reductions[at - prefix];
                word |= uint64_t(byte) << (8 * j);
            }
        }
        channel.absorb_words(word, count);
    }
    channel.store(*proof.opening_session);
}

__global__ void assemble(LayerProof proof, const uint8_t* opening,
                         const akita_cuda::OpeningWireRecords* opening_records, const unsigned* valid) {
    const auto info = *opening_records;
    const size_t before = 16 + proof.reduction_bytes;
    const bool success = *valid && info.success && info.size <= proof.capacity - before;
    if (!blockIdx.x && !threadIdx.x) *proof.records = {success ? before + info.size : 0, unsigned(success)};
    if (!success) return;
    constexpr char magic[] = "QW18PROF";
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < before + info.size;
         i += size_t(gridDim.x) * blockDim.x) {
        if (i < 8) proof.bytes[i] = uint8_t(magic[i]);
        else if (i < 16) proof.bytes[i] = uint8_t(uint64_t(proof.reduction_bytes) >> (8 * (i - 8)));
        else if (i < before) proof.bytes[i] = proof.reductions[i - 16];
        else proof.bytes[i] = opening[i - before];
    }
}

__global__ void reset(unsigned* valid) { *valid = 1; }

size_t step_bytes(const Reduction<AttentionClaim, AttentionClaimOutput>& r) {
    return attention_claim_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<ScoreBatch, ScoreBatchOutput>& r) { return score_batch_workspace_bytes(r.input); }

size_t step_bytes(const Reduction<AttentionDivision, RelationResult>& r) {
    return attention_division_workspace_bytes(r.input);
}
size_t step_bytes(const Reduction<SiluRelation, SiluResult>& r) {
    return silu_relation_workspace_bytes(r.input);
}

size_t step_bytes(ClaimBases) { return 0; }
size_t step_bytes(ClaimWeights) { return 0; }
size_t step_bytes(ClaimBatch) { return 0; }
size_t step_bytes(ClaimTotal) { return 0; }
size_t step_bytes(CheckClaimTotal) { return 0; }
size_t step_bytes(MaximumSums) { return 0; }
size_t step_bytes(const Reduction<DenseOpening, DenseOpeningResult>& r) {
    return dense_opening_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<ExponentRelation, RelationResult>& r) {
    return exponent_relation_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<ProjectionBatch, ProjectionBatchOutput>& r) {
    return projection_batch_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<MaximumInput, MaximumOutput>& r) {
    return maximum_workspace_bytes(r.input);
}

size_t step_bytes(const Reduction<ProjectionDigitReduction, ProjectionDigitResult>& r) {
    return projection_digits_workspace_bytes(r.input);
}

size_t step_bytes(Draw) { return 0; }
size_t step_bytes(Send) { return 0; }
size_t step_bytes(Mark) { return 0; }
size_t step_bytes(const Reduction<ProductInput, ProductOutput>& r) { return product_workspace_bytes(r.input); }
size_t step_bytes(const Reduction<LookupInput, LookupOutput>& r) { return lookup_workspace_bytes(r.input); }
size_t step_bytes(const Reduction<SelectorInput, SelectorOutput>& r) { return selector_workspace_bytes(r.input); }

cudaError_t record(Draw step, void*, size_t, cudaStream_t stream) {
    return record_challenges(step, stream);
}

cudaError_t record(Send step, void*, size_t, cudaStream_t stream) {
    return record_field_message(step, stream);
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

cudaError_t record(const Reduction<ScoreBatch, ScoreBatchOutput>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_score_batch(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<AttentionDivision, RelationResult>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_attention_division(r.input, r.output, work, bytes, stream);
}
cudaError_t record(const Reduction<SiluRelation, SiluResult>& r, void* work, size_t bytes, cudaStream_t stream) {
    return record_silu_relation(r.input, r.output, work, bytes, stream);
}

cudaError_t record(MaximumSums sums, void*, size_t, cudaStream_t stream) {
    return record_maximum_sums(sums, stream);
}
cudaError_t record(CheckClaimTotal total, void*, size_t, cudaStream_t stream) {
    return record_check_claim_total(total, stream);
}
cudaError_t record(ClaimTotal total, void*, size_t, cudaStream_t stream) {
    return record_claim_total(total, stream);
}
cudaError_t record(ClaimBatch batch, void*, size_t, cudaStream_t stream) {
    return record_claim_batch(batch, stream);
}
cudaError_t record(ClaimBases bases, void*, size_t, cudaStream_t stream) {
    return record_claim_bases(bases, stream);
}

cudaError_t record(ClaimWeights weights, void*, size_t, cudaStream_t stream) {
    return record_claim_weights(weights, stream);
}
cudaError_t record(const Reduction<DenseOpening, DenseOpeningResult>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_dense_opening(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<ExponentRelation, RelationResult>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_exponent_relation(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<ProjectionBatch, ProjectionBatchOutput>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_projection_batch(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<MaximumInput, MaximumOutput>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_maximum(r.input, r.output, work, bytes, stream);
}

cudaError_t record(const Reduction<ProjectionDigitReduction, ProjectionDigitResult>& r, void* work, size_t bytes,
                   cudaStream_t stream) {
    return record_projection_digits(r.input, r.output, work, bytes, stream);
}

size_t input_bytes(akita_cuda::CommitmentWorkspace w) {
    return (w.input_words * sizeof(uint32_t) + 255) & ~size_t{255};
}

__global__ void mark_layer(uint64_t* out) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    *out = now;
}

cudaError_t record(Mark step, void*, size_t, cudaStream_t stream) {
    mark_layer<<<1, 1, 0, stream>>>(step.time);
    return cudaPeekAtLastError();
}

struct CommitmentRange {
    ForwardBoundary ready;
    unsigned first, count;
};

struct CommitmentBranch {
    cudaStream_t stream{};
    cudaEvent_t done{};
    akita_cuda::CommitmentWorkspace scratch{};
    std::vector<CommitmentRange> ranges;
};

cudaError_t selector_ranges(const LayerInput& in, unsigned group, std::vector<CommitmentRange>& ranges) {
    if (!in.selector_keys || !in.selector_writes || !in.selector_write_count) return cudaSuccess;
    const auto input = layer_selector_commitment(in.commitments, group);
    if (!input.rows) return cudaSuccess;
    if (!input.batch_blocks) return cudaErrorInvalidValue;
    const size_t base = uintptr_t(input.keys) - uintptr_t(in.selector_keys);
    const size_t span = input.rows_per_block, limit = base + input.rows;
    const size_t count = 1 + (input.rows - 1) / span;
    if (count > UINT32_MAX) return cudaErrorInvalidValue;

    struct Block { size_t written{}; ForwardBoundary ready{input_normalization}; };
    std::vector<Block> blocks(count);
    for (size_t i = 0; i < in.selector_write_count; ++i) {
        const auto write = in.selector_writes[i];
        if (!write.stride || write.ready >= forward_boundaries) return cudaErrorInvalidValue;
        if (!write.count || write.first >= limit) continue;
        const size_t first = write.first >= base ? 0 : 1 + (base - write.first - 1) / write.stride;
        const size_t end = std::min(write.count, 1 + (limit - write.first - 1) / write.stride);
        for (size_t j = first; j < end;) {
            const size_t row = write.first + j * write.stride;
            const size_t id = (row - base) / span;
            const size_t room = std::min(span - (row - base) % span, limit - row);
            const size_t n = std::min(end - j, 1 + (room - 1) / write.stride);
            blocks[id].written += n;
            blocks[id].ready = std::max(blocks[id].ready, write.ready);
            j += n;
        }
    }
    for (size_t i = 0; i < count; ++i)
        if (blocks[i].written != std::min(span, input.rows - i * span)) return cudaErrorInvalidValue;

    // Keep the native NTT batches and use the last writer for each batch.
    // Reorder their launches without fragmenting them or changing output offsets.
    for (size_t first = 0; first < count; first += input.batch_blocks) {
        const size_t end = std::min(count, first + input.batch_blocks);
        auto ready = blocks[first].ready;
        for (size_t i = first + 1; i < end; ++i) ready = std::max(ready, blocks[i].ready);
        ranges.push_back({ready, unsigned(first), unsigned(end - first)});
    }
    std::stable_sort(ranges.begin(), ranges.end(),
        [](const auto& a, const auto& b) { return a.ready < b.ready; });
    if (ranges.front().ready == down_projection) ranges.clear();
    return cudaSuccess;
}

struct CommitmentBranches {
    cudaEvent_t started{}, forward_done{};
    cudaEvent_t ready[forward_boundaries]{};
    bool staged{};
    std::vector<CommitmentBranch> work;
    ~CommitmentBranches() {
        for (const auto& branch : work) {
            if (branch.done) cudaEventDestroy(branch.done);
            if (branch.stream) cudaStreamDestroy(branch.stream);
        }
        for (auto event : ready) if (event) cudaEventDestroy(event);
        if (forward_done) cudaEventDestroy(forward_done);
        if (started) cudaEventDestroy(started);
    }
};

size_t aligned_bytes(size_t bytes) {
    return (bytes + 255) & ~size_t{255};
}

size_t independent_commitment_bytes(const LayerInput& in) {
    size_t bytes = aligned_bytes(forward_workspace_bytes(in.shape));
    for (unsigned i = 0; i < in.fresh_count; ++i) {
        const auto scratch = layer_commitment_workspace(in.commitments, in.fresh_groups[i]);
        bytes += input_bytes(scratch) + aligned_bytes(scratch.product_words * sizeof(uint32_t));
    }
    return bytes;
}

cudaError_t prepare_commitment_branches(const LayerInput& in, void* work, CommitmentBranches& branches) {
    if (!in.fresh_count || in.commitment_work.inputs || in.commitment_work.products) return cudaSuccess;
    try {
        branches.work.resize(in.fresh_count);
        for (unsigned i = 0; i < in.fresh_count; ++i) {
            auto& ranges = branches.work[i].ranges;
            const auto status = selector_ranges(in, in.fresh_groups[i], ranges);
            if (status != cudaSuccess) return status;
            branches.staged |= !ranges.empty();
        }
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    auto status = cudaEventCreateWithFlags(&branches.started, cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&branches.forward_done, cudaEventDisableTiming);
    if (branches.staged)
        for (auto& event : branches.ready)
            if (status == cudaSuccess) status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    auto* cursor = static_cast<uint8_t*>(work) + aligned_bytes(forward_workspace_bytes(in.shape));
    for (unsigned i = 0; status == cudaSuccess && i < in.fresh_count; ++i) {
        auto& branch = branches.work[i];
        branch.scratch = layer_commitment_workspace(in.commitments, in.fresh_groups[i]);
        branch.scratch.inputs = reinterpret_cast<uint32_t*>(cursor);
        cursor += input_bytes(branch.scratch);
        branch.scratch.products = reinterpret_cast<uint32_t*>(cursor);
        cursor += aligned_bytes(branch.scratch.product_words * sizeof(uint32_t));
        status = cudaStreamCreateWithFlags(&branch.stream, cudaStreamNonBlocking);
        if (status == cudaSuccess) status = cudaEventCreateWithFlags(&branch.done, cudaEventDisableTiming);
    }
    return status;
}

cudaError_t record_commit_branch(const LayerInput& in, unsigned i, const CommitmentBranches& branches,
                                 cudaEvent_t ready) {
    const auto& branch = branches.work[i];
    const unsigned group = in.fresh_groups[i];
    const bool staged = !branch.ranges.empty();
    auto status = cudaStreamWaitEvent(branch.stream, staged ? branches.ready[branch.ranges.front().ready] : ready);
    if (status == cudaSuccess && in.timing.commits)
        mark_layer<<<1, 1, 0, branch.stream>>>(in.timing.commits + 2 * i);
    if (status == cudaSuccess && staged) {
        auto previous = branch.ranges.front().ready;
        for (const auto& range : branch.ranges) {
            if (range.ready != previous) status = cudaStreamWaitEvent(branch.stream, branches.ready[range.ready]);
            if (status == cudaSuccess)
                status = record_selector_inner(in.commitments, group, range.first, range.count, branch.scratch, branch.stream);
            if (status != cudaSuccess) break;
            previous = range.ready;
        }
        if (status == cudaSuccess)
            status = finish_selector_commitment(in.commitments, group, branch.scratch, branch.stream);
    } else if (status == cudaSuccess) {
        status = record_layer_commitment(in.commitments, group, branch.scratch, branch.stream);
    }
    if (status == cudaSuccess && in.timing.commits)
        mark_layer<<<1, 1, 0, branch.stream>>>(in.timing.commits + 2 * i + 1);
    const auto end = cudaEventRecord(branch.done, branch.stream);
    return status == cudaSuccess ? end : status;
}

struct HashBranch {
    cudaStream_t stream{};
    cudaEvent_t done{};
    std::vector<cudaEvent_t> ready;
    ~HashBranch() {
        for (auto event : ready) if (event) cudaEventDestroy(event);
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
    }
};

cudaError_t prepare_hash_branch(const LayerInput& in, HashBranch& hash) {
    if (!in.proof.opening_session || !in.timing.reduction_offsets) return cudaSuccess;
    try {
        hash.ready.resize(in.timing.count);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    auto status = cudaStreamCreateWithFlags(&hash.stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&hash.done, cudaEventDisableTiming);
    for (auto& event : hash.ready)
        if (status == cudaSuccess) status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    return status;
}

cudaError_t record_model(const LayerInput& in, void* work, size_t bytes, cudaStream_t stream,
                         const CommitmentBranches& branches, const HashBranch& hash) {
    const auto* ends = in.timing.ends;
    auto* points = in.timing.device;
    if (points) mark_layer<<<1, 1, 0, stream>>>(points);
    reset<<<1, 1, 0, stream>>>(in.trace.valid);
    auto status = cudaSuccess;
    if (!branches.work.empty()) {
        status = cudaEventRecord(branches.started, stream);
        if (status != cudaSuccess) return status;
        for (unsigned i = 0; status == cudaSuccess && i < in.fresh_count; ++i)
            if (in.fresh_groups[i] == 0)
                status = record_commit_branch(in, i, branches, branches.started);
    }
    if (status != cudaSuccess) return status;
    const auto forward = record_forward(in.blas, stream, in.shape, in.forward, in.trace, *in.digits,
                                        work, bytes, branches.staged ? branches.ready : nullptr);
    if (forward != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    if (points) mark_layer<<<1, 1, 0, stream>>>(points + 1);
    if (in.checkpoints) {
        const auto saved = cudaMemcpyAsync(in.checkpoints, in.trace.valid, sizeof(unsigned),
                                           cudaMemcpyDeviceToDevice, stream);
        if (saved != cudaSuccess) return saved;
    }
    if (!branches.work.empty()) {
        status = cudaEventRecord(branches.forward_done, stream);
        if (status != cudaSuccess) return status;
        for (unsigned i = 0; status == cudaSuccess && i < in.fresh_count; ++i)
            if (in.fresh_groups[i] != 0)
                status = record_commit_branch(in, i, branches, branches.forward_done);
        if (status != cudaSuccess) return status;
        for (const auto& branch : branches.work) {
            status = cudaStreamWaitEvent(stream, branch.done);
            if (status != cudaSuccess) return status;
        }
    } else {
        for (unsigned i = 0; i < in.fresh_count; ++i) {
            if (in.timing.commits) mark_layer<<<1, 1, 0, stream>>>(in.timing.commits + 2 * i);
            status = record_layer_commitment(in.commitments, in.fresh_groups[i], in.commitment_work, stream);
            if (status != cudaSuccess) return status;
            if (in.timing.commits) mark_layer<<<1, 1, 0, stream>>>(in.timing.commits + 2 * i + 1);
        }
    }
    if (points) mark_layer<<<1, 1, 0, stream>>>(points + 2);
    const auto statement = in.statement;
    status = cudaMemcpyAsync(statement.transcript, statement.initial, sizeof(akita_cuda::Duplex),
                                  cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return status;
    status = record_statement(statement.transcript, statement.words, statement.count,
                              statement.digests, statement.digest_count, stream);
    if (status != cudaSuccess) return status;
    if (points) mark_layer<<<1, 1, 0, stream>>>(points + 3);
    unsigned phase = 0;
    for (unsigned i = 0; i < in.step_count; ++i) {
        status = std::visit([&](const auto& step) { return record(step, work, bytes, stream); }, in.steps[i]);
        if (status != cudaSuccess) return status;
        if (in.checkpoints) {
            status = cudaMemcpyAsync(in.checkpoints + i + 1, in.trace.valid, sizeof(unsigned),
                                     cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) return status;
        }
        if (phase < in.timing.count && ends[phase] == i + 1) {
            if (points) mark_layer<<<1, 1, 0, stream>>>(points + 4 + phase);
            if (hash.stream) {
                status = cudaEventRecord(hash.ready[phase], stream);
                if (status == cudaSuccess) status = cudaStreamWaitEvent(hash.stream, hash.ready[phase]);
                if (status != cudaSuccess) return status;
                const auto* offsets = in.timing.reduction_offsets;
                opening_session<<<1, 32, 0, hash.stream>>>(in.proof, phase ? offsets[phase - 1] : 0,
                    offsets[phase], phase == 0, phase + 1 == in.timing.count);
            }
            ++phase;
        }
    }
    if (hash.stream) {
        status = cudaEventRecord(hash.done, hash.stream);
        if (status == cudaSuccess) status = cudaStreamWaitEvent(stream, hash.done);
        if (status != cudaSuccess) return status;
    } else if (in.proof.opening_session) {
        opening_session<<<1, 32, 0, stream>>>(in.proof, 0, in.proof.reduction_bytes, true, true);
    }
    if (points) mark_layer<<<1, 1, 0, stream>>>(points + 4 + in.timing.count);
    return cudaPeekAtLastError();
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


cudaError_t record_field_message(Send step, cudaStream_t stream) {
    if (!step.transcript || (step.count && (!step.values || !step.proof))) return cudaErrorInvalidValue;
    if (!step.count) return cudaSuccess;
    send<<<1, 32, 0, stream>>>(step);
    return cudaPeekAtLastError();
}

struct LayerPlan {
    cudaGraphExec_t model;
    const akita_cuda::AkitaOpeningPlan* opening;
    LayerProof proof;
    const unsigned* valid;
    uint64_t* last;
};

size_t layer_step_workspace_bytes(const LayerStep& step) {
    return std::visit([](const auto& value) { return step_bytes(value); }, step);
}

size_t layer_workspace_bytes(const LayerInput& in) {
    size_t peak = forward_workspace_bytes(in.shape);
    if (!peak || (in.step_count && !in.steps)) return 0;
    if (in.fresh_count && !in.fresh_groups) return 0;
    if (in.fresh_count && !in.commitment_work.inputs && !in.commitment_work.products)
        peak = std::max(peak, independent_commitment_bytes(in));
    for (unsigned i = 0; i < in.step_count; ++i)
        peak = std::max(peak, layer_step_workspace_bytes(in.steps[i]));
    return peak;
}

cudaError_t prepare_layer(LayerPlan** result, const LayerInput& in, void* work, size_t bytes, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    const size_t need = layer_workspace_bytes(in);
    if (!need || !work || bytes < need || !in.blas || !in.digits || !in.opening || !in.trace.valid ||
        !in.statement.initial || !in.statement.transcript || in.statement.initial == in.statement.transcript ||
        !in.commitments || (in.fresh_count && !in.fresh_groups)) return cudaErrorInvalidValue;
    if (in.timing.device) {
        if (in.timing.count && !in.timing.ends) return cudaErrorInvalidValue;
        unsigned last = 0;
        for (unsigned i = 0; i < in.timing.count; ++i) {
            if (in.timing.ends[i] <= last || in.timing.ends[i] > in.step_count) return cudaErrorInvalidValue;
            last = in.timing.ends[i];
        }
    }
    if (in.timing.reduction_offsets) {
        if (!in.timing.count || !in.timing.ends ||
            in.timing.ends[in.timing.count - 1] != in.step_count ||
            in.timing.reduction_offsets[in.timing.count - 1] != in.proof.reduction_bytes)
            return cudaErrorInvalidValue;
        size_t previous = 0;
        for (unsigned i = 0; i < in.timing.count; ++i) {
            if (in.timing.reduction_offsets[i] < previous ||
                in.timing.reduction_offsets[i] > in.proof.reduction_bytes)
                return cudaErrorInvalidValue;
            previous = in.timing.reduction_offsets[i];
        }
    }
    const auto* opening = akita_cuda::opening_graph(in.opening);
    if (!opening) return cudaErrorInvalidValue;
    const auto proof = in.proof;
    if (proof.opening_session && (!proof.standalone_session_id || !proof.reductions ||
        !proof.bytes || !proof.records || proof.capacity < 16 || proof.reduction_bytes > proof.capacity - 16 ||
        akita_cuda::opening_capacity(opening) > proof.capacity - 16 - proof.reduction_bytes))
        return cudaErrorInvalidValue;
    if (cublasSetStream(in.blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(in.blas, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    CommitmentBranches branches;
    HashBranch hash;
    auto status = prepare_commitment_branches(in, work, branches);
    if (status == cudaSuccess) status = prepare_hash_branch(in, hash);
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    status = record_model(in, work, bytes, stream, branches, hash);
    cudaGraph_t capture{};
    const auto ended = cudaStreamEndCapture(stream, &capture);
    cudaGraphExec_t executable{};
    if (status == cudaSuccess) status = ended;
    if (status == cudaSuccess) status = cudaGraphInstantiate(&executable, capture, 0);
    if (capture) cudaGraphDestroy(capture);
    if (status != cudaSuccess) return status;
    auto* last = in.timing.device ? in.timing.device + 5 + in.timing.count : nullptr;
    auto* plan = new (std::nothrow) LayerPlan{executable, opening, proof, in.trace.valid, last};
    if (!plan) {
        cudaGraphExecDestroy(executable);
        return cudaErrorMemoryAllocation;
    }
    *result = plan;
    return cudaSuccess;
}

cudaError_t launch_layer_model(const LayerPlan* layer, cudaStream_t stream) {
    return layer ? cudaGraphLaunch(layer->model, stream) : cudaErrorInvalidValue;
}

cudaError_t launch_layer_opening(const LayerPlan* layer, cudaStream_t stream) {
    if (!layer) return cudaErrorInvalidValue;
    const auto status = akita_cuda::launch_opening_graph(layer->opening, stream);
    if (status != cudaSuccess) return status;
    if (layer->last) mark_layer<<<1, 1, 0, stream>>>(layer->last);
    if (!layer->proof.opening_session) {
        if (layer->last) mark_layer<<<1, 1, 0, stream>>>(layer->last + 1);
        return cudaPeekAtLastError();
    }
    const unsigned blocks = unsigned(std::min<size_t>((layer->proof.capacity - 1) / 128 + 1, 4096));
    assemble<<<blocks, 128, 0, stream>>>(layer->proof, akita_cuda::opening_bytes(layer->opening),
        akita_cuda::opening_records(layer->opening), layer->valid);
    if (layer->last) mark_layer<<<1, 1, 0, stream>>>(layer->last + 1);
    return cudaPeekAtLastError();
}

cudaError_t launch_layer(const LayerPlan* layer, cudaStream_t stream) {
    const auto status = launch_layer_model(layer, stream);
    return status == cudaSuccess ? launch_layer_opening(layer, stream) : status;
}

void free_layer(LayerPlan* layer) {
    if (!layer) return;
    cudaGraphExecDestroy(layer->model);
    delete layer;
}

} // namespace qwen_cuda
