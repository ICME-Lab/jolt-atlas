#include "fold_search.cuh"
#include "duplex.cuh"
#include "opening_kernels.cuh"
#include "physical_math.cuh"
#include "proof_wire.cuh"
#include "sparse_rank.cuh"
#include "sparse_roots.cuh"

#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128, nonce_limit = 1 << 12;

unsigned grid(size_t size) { return unsigned(std::min<size_t>(65535, (size + threads - 1) / threads)); }

struct Shell {
    SparseStream shape;
    Rank first_space, space;
    const Rank* binomials;
};

struct ResponseStats {
    ExactNorm norm;
    uint64_t rice_bits;
};

struct Response {
    FoldResponsePlan* fold{};
    uint32_t* offsets{};
    int64_t* values{};
    unsigned* success{};
    ResponseStats* stats{};
    unsigned blocks{};
};

struct Group {
    Shell shell{};
    FoldTerm* output{};
    FoldTerm* pool{};
    unsigned* flags{};
    unsigned* ranks{};
    std::vector<Response> responses;
    ResponseBounds bounds{};
    ExactNorm* totals{};
    int64_t* roots{};
};

__device__ uint64_t device_nanoseconds() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__global__ void begin(const Duplex* original, const unsigned* prior, FoldSearchRecords* result,
                      cudaGraphConditionalHandle repeat) {
    result->nonce = result->trials = 0;
    result->search_start_ns = device_nanoseconds();
    result->search_elapsed_ns = 0;
    result->success = result->proof_size = 0;
    cudaGraphSetConditional(repeat, (!prior || *prior) && original->absorb <= 17 && original->squeeze <= 17);
}

__global__ void preview(const Duplex* original, FoldSearchRecords* result) {
    auto transcript = DuplexWarp(*original);
    transcript.absorb_words(result->nonce, 1);
    transcript.store(result->transcript);
    if (!threadIdx.x) {
        result->work_nonce = 0;
        result->work_ok = result->trial_ok = 1;
    }
}

__global__ void squeeze(FoldSearchRecords* result, uint64_t* message, size_t count) {
    if (!result->work_ok) {
        if (!threadIdx.x) result->trial_ok = 0;
        return;
    }
    auto transcript = DuplexWarp(result->transcript);
    const unsigned lane = threadIdx.x;
    transcript.absorb_at = 0;
    for (size_t at = 0; at < count;) {
        if (transcript.squeeze_at == 17) {
            transcript.word = keccak(transcript.word, lane);
            transcript.squeeze_at = 0;
        }
        const unsigned take = unsigned(min(size_t(17 - transcript.squeeze_at), count - at));
        if (lane >= transcript.squeeze_at && lane < transcript.squeeze_at + take)
            message[at + lane - transcript.squeeze_at] = transcript.word;
        at += take;
        transcript.squeeze_at += take;
    }
    transcript.store(result->transcript);
}

__device__ bool decode(Shell shell, const uint64_t* message, unsigned index, FoldTerm* terms) {
    const auto s = shell.shape;
    const unsigned weight = s.pm1 + s.pm2;
    const uint64_t start = uint64_t(index) * s.candidate_bits;
    Rank first, second;
    if (!split_rank(read_rank(message, start + weight, s.candidate_bits - weight),
                    shell.first_space, shell.space, s.pm2, first, second)) return false;
    unrank(first, shell.binomials, s.degree + 1, s.degree, s.pm1, terms);
    unrank(second, shell.binomials, s.degree + 1, s.degree - s.pm1, s.pm2, terms + s.pm1);
    map_complement(terms, s.pm1, s.pm2);
    for (unsigned i = 0; i < weight; ++i) {
        const int magnitude = 1 + int(i >= s.pm1);
        const unsigned bit = unsigned(read_rank(message, start + i, 1));
        terms[i].coefficient = int16_t(magnitude - 2 * int(bit) * magnitude);
    }
    return true;
}

__device__ void embed(SparseStream s, FoldTerm& term) {
    term.position = uint16_t(term.position * (s.ambient_degree / s.degree));
}

__global__ void decode_all(Shell shell, const uint64_t* message, FoldTerm* out, FoldSearchRecords* result) {
    if (!result->work_ok) return;
    const auto s = shell.shape;
    const unsigned weight = s.pm1 + s.pm2;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < s.count;
         i += gridDim.x * blockDim.x) {
        auto* terms = out + i * weight;
        if (decode(shell, message, i, terms)) {
            for (unsigned j = 0; j < weight; ++j) embed(s, terms[j]);
        } else {
            atomicExch(&result->trial_ok, 0u);
        }
    }
}

__global__ void filter(Shell shell, const uint64_t* message, FoldTerm* pool,
                       unsigned* flags, const FoldSearchRecords* result) {
    const bool work_ok = result->work_ok;
    const auto s = shell.shape;
    const unsigned lane = threadIdx.x % 32, weight = s.pm1 + s.pm2;
    const unsigned frequencies = s.degree / 2;
    const uint64_t radius = (s.pm1 + 2u * s.pm2) * s.root_error;
    const Rank bound = Rank(s.norm_threshold) * s.norm_threshold << (2 * s.root_scale_bits);
    for (size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32; i < s.candidates;
         i += size_t(gridDim.x) * blockDim.x / 32) {
        auto* terms = pool + i * weight;
        bool valid = work_ok && lane == 0 && decode(shell, message, i, terms);
        valid = __shfl_sync(0xffffffff, valid, 0);
        __syncwarp();
        if (valid) for (unsigned f = lane; f < frequencies; f += 32) {
            int64_t re = 0, im = 0;
            for (unsigned j = 0; j < weight; ++j) {
                const FoldTerm term = terms[j];
                const unsigned at = term.position * frequencies + f;
                re += s.cosines[at] * term.coefficient;
                im += s.sines[at] * term.coefficient;
            }
            const Rank x = uint64_t(re < 0 ? -re : re) + radius;
            const Rank y = uint64_t(im < 0 ? -im : im) + radius;
            valid &= x * x + y * y <= bound;
        }
        valid = __all_sync(0xffffffff, valid);
        if (!lane) flags[i] = valid;
    }
}

__global__ void compact(SparseStream s, const FoldTerm* pool, const unsigned* flags,
                        const unsigned* ranks, FoldTerm* out, FoldSearchRecords* result) {
    if (!result->work_ok) return;
    const size_t first = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!first && ranks[s.candidates - 1] + flags[s.candidates - 1] < s.count)
        atomicExch(&result->trial_ok, 0u);
    const unsigned weight = s.pm1 + s.pm2;
    for (size_t i = first; i < s.candidates; i += gridDim.x * blockDim.x) {
        if (!flags[i] || ranks[i] >= s.count) continue;
        for (unsigned j = 0; j < weight; ++j) {
            auto term = pool[i * weight + j];
            embed(s, term);
            out[size_t(ranks[i]) * weight + j] = term;
        }
    }
}

__device__ ResponseStats reduce_stats(ResponseStats value, ResponseStats* local) {
    local[threadIdx.x] = value;
    for (unsigned n = threads / 2; n; n >>= 1) {
        __syncthreads();
        if (threadIdx.x < n) {
            auto& a = local[threadIdx.x];
            const auto b = local[threadIdx.x + n];
            a.norm = add_norm(a.norm, b.norm);
            a.rice_bits += b.rice_bits;
        }
    }
    return threadIdx.x == 0 ? local[0] : ResponseStats{};
}

__global__ void probe(const int64_t* values, size_t count, const unsigned* fold_success,
                      ResponseBounds bounds, ResponseStats* out) {
    if (!*fold_success) return;
    __shared__ ResponseStats local[threads];
    ResponseStats stats{};
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int64_t x = values[i];
        const uint64_t mag = uint64_t(x < 0 ? -x : x);
        const bool outside = mag > (x < 0 ? bounds.negative : bounds.positive);
        stats.norm.overflow |= outside ? 2 : 0;
        if (bounds.check_l2) stats.norm = add_norm(stats.norm, {wide(mag, mag), 0});
        if (bounds.rice_width) {
            const uint64_t u = (uint64_t(x) << 1) ^ (x < 0 ? UINT64_MAX : 0);
            stats.norm.overflow |= u >= (uint64_t{1} << bounds.rice_width) ? 2 : 0;
            stats.rice_bits += (u >> bounds.rice_low_bits) + 1 + bounds.rice_low_bits;
        }
    }
    stats = reduce_stats(stats, local);
    if (!threadIdx.x) out[blockIdx.x] = stats;
}

__global__ void merge_stats(const ResponseStats* partials, unsigned blocks, const unsigned* fold_success,
                            ResponseBounds bounds, ExactNorm* total) {
    if (!*fold_success) {
        if (!threadIdx.x) *total = {{}, 2};
        return;
    }
    __shared__ ResponseStats local[threads];
    ResponseStats stats{};
    for (unsigned i = threadIdx.x; i < blocks; i += threads) {
        const auto part = partials[i];
        stats.norm = add_norm(stats.norm, part.norm);
        stats.rice_bits += part.rice_bits;
    }
    stats = reduce_stats(stats, local);
    if (!threadIdx.x) {
        if (bounds.rice_width && stats.rice_bits > uint64_t(bounds.rice_payload_bytes) * 8)
            stats.norm.overflow |= 2;
        *total = stats.norm;
    }
}

__global__ void check_group(const ExactNorm* totals, unsigned count, ResponseBounds bounds,
                             FoldSearchRecords* result) {
    ExactNorm norm{};
    for (unsigned i = 0; i < count; ++i) norm = add_norm(norm, totals[i]);
    const auto a = norm.sum, b = bounds.l2_sq_cap;
    if ((norm.overflow & 2) || (bounds.check_l2 &&
        ((norm.overflow & 1) || a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo))))
        result->trial_ok = 0;
}

__global__ void finish(FoldSearchRecords* result, unsigned work_bits, uint8_t* proof,
                       cudaGraphConditionalHandle repeat) {
    result->trials = result->nonce + 1;
    result->search_elapsed_ns = device_nanoseconds() - result->search_start_ns;
    if (result->work_ok && result->trial_ok) {
        unsigned size = encode_nonce(proof, 0, result->nonce);
        if (work_bits) size = encode_nonce(proof, size, result->work_nonce);
        result->proof_size = size;
        result->success = 1;
        cudaGraphSetConditional(repeat, 0);
    } else {
        cudaGraphSetConditional(repeat, result->work_ok && ++result->nonce < nonce_limit);
    }
}

} // namespace

struct FoldSearchPlan {
    cudaGraphExec_t executable{};
    std::vector<Group> groups;
    uint64_t* message{};
    void* scan{};
    size_t scan_bytes{};
    GrindWork* grind{};
};

namespace {

cudaError_t prepare_group(Group& group, FoldSearchGroup input, size_t& scan_bytes, size_t& message_words) {
    auto s = input.stream;
    const unsigned weight = s.pm1 + s.pm2;
    const bool filtered = s.norm_threshold != 0;
    const bool builtin_roots = filtered && !s.cosines;
    if (s.degree < 32 || s.degree > 2048 || (s.degree & (s.degree - 1))
        || s.ambient_degree > 2048 || s.ambient_degree < s.degree || s.ambient_degree % s.degree
        || s.pm1 > s.degree || s.pm2 > s.degree - s.pm1 || !weight || !s.count
        || s.count > s.candidates || s.candidates > INT32_MAX || size_t(s.count) * weight > UINT32_MAX
        || s.candidate_bits < weight || s.candidate_bits - weight > 128
        || uint64_t(s.candidates) * s.candidate_bits > (uint64_t{1} << 27)
        || !input.challenges || !input.responses || !input.response_count
        || bool(s.cosines) != bool(s.sines) || (!filtered && (s.candidates != s.count || s.cosines))
        || (builtin_roots && s.degree != 64 && s.degree != 128)
        || (s.cosines && (!s.root_scale_bits || s.root_scale_bits > 56))
        || s.norm_threshold > UINT32_MAX)
        return cudaErrorInvalidValue;

    if (builtin_roots) {
        s.root_scale_bits = 48;
        s.root_error = 1;
    }
    if (filtered) {
        const Rank scale = Rank{1} << s.root_scale_bits;
        const Rank l1 = s.pm1 + 2u * s.pm2;
        if (l1 * (scale + 2 * Rank(s.root_error)) > INT64_MAX
            || scale * s.norm_threshold > INT64_MAX) return cudaErrorInvalidValue;
    }
    const unsigned rows = s.degree + 1;
    std::vector<Rank> table(size_t(rows) * (std::max(s.pm1, s.pm2) + 1));
    std::fill_n(table.data(), rows, Rank{1});
    constexpr Rank limit = ~Rank{0};
    for (unsigned k = 1; k <= std::max(s.pm1, s.pm2); ++k) {
        auto* column = table.data() + size_t(k) * rows;
        for (unsigned n = k; n <= s.degree; ++n) {
            const Rank a = column[n - 1], b = (column - rows)[n - 1];
            column[n] = limit - a < b ? limit : a + b;
        }
    }
    const Rank a = table[size_t(s.pm1) * rows + s.degree];
    const Rank b = table[size_t(s.pm2) * rows + (s.degree - s.pm1)];
    if (a == limit || b == limit || limit / a < b) return cudaErrorInvalidValue;
    const Rank space = a * b;
    const unsigned rank_bits = s.candidate_bits - weight;
    if (rank_bits == 128) {
        if (!filtered || space <= (Rank{1} << 127)) return cudaErrorInvalidValue;
    } else {
        const Rank range = Rank{1} << rank_bits;
        if ((!filtered && (range > space || space / range >= 2))
            || (filtered && (range < space || (range > 1 && space <= (range >> 1)))))
            return cudaErrorInvalidValue;
    }

    Rank* binomials = nullptr;
    auto status = cudaMalloc(&binomials, table.size() * sizeof(Rank));
    group.shell = {s, a, space, binomials};
    group.output = input.challenges;
    group.bounds = input.bounds;
    const auto bounds = input.bounds;
    if (bounds.rice_width > 63 || (bounds.rice_width && (!bounds.rice_payload_bytes ||
        bounds.rice_low_bits > bounds.rice_width || input.response_count != 1)))
        return cudaErrorInvalidValue;
    message_words = std::max(message_words, size_t((uint64_t(s.candidates) * s.candidate_bits + 63) / 64));
    if (status == cudaSuccess) status = cudaMemcpy(binomials, table.data(), table.size() * sizeof(Rank), cudaMemcpyHostToDevice);
    if (status == cudaSuccess && builtin_roots) {
        const unsigned frequencies = s.degree / 2;
        const size_t count = size_t(s.degree) * frequencies;
        std::vector<int64_t> roots(2 * count);
        for (unsigned i = 0; i < s.degree; ++i) for (unsigned f = 0; f < frequencies; ++f) {
            const size_t at = size_t(i) * frequencies + f;
            const unsigned angle = i * (2 * f + 1) * (128 / s.degree);
            roots[at] = certified_cos(angle);
            roots[count + at] = certified_cos(64 - angle);
        }
        status = cudaMalloc(&group.roots, roots.size() * sizeof(int64_t));
        if (status == cudaSuccess) {
            group.shell.shape.cosines = group.roots;
            group.shell.shape.sines = group.roots + count;
            status = cudaMemcpy(group.roots, roots.data(), roots.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
        }
    }
    if (status == cudaSuccess && filtered) status = cudaMalloc(&group.pool, size_t(s.candidates) * weight * sizeof(FoldTerm));
    if (status == cudaSuccess && filtered) status = cudaMalloc(&group.flags, size_t(s.candidates) * sizeof(unsigned));
    if (status == cudaSuccess && filtered) status = cudaMalloc(&group.ranks, size_t(s.candidates) * sizeof(unsigned));
    size_t bytes = 0;
    if (status == cudaSuccess && filtered)
        status = cub::DeviceScan::ExclusiveSum(nullptr, bytes, group.flags, group.ranks, s.candidates);
    scan_bytes = std::max(scan_bytes, bytes);

    group.responses.resize(input.response_count);
    if (status == cudaSuccess) status = cudaMalloc(&group.totals, size_t(input.response_count) * sizeof(ExactNorm));
    for (unsigned i = 0; status == cudaSuccess && i < input.response_count; ++i) {
        const auto& job = input.responses[i];
        auto& response = group.responses[i];
        auto fold = job.input;
        if (!job.output || job.first_challenge >= s.count || fold.blocks > s.count - job.first_challenge
            || fold.degree != s.ambient_degree) return cudaErrorInvalidValue;
        std::vector<uint32_t> offsets(size_t(fold.blocks) + 1);
        for (size_t j = 0; j < offsets.size(); ++j) offsets[j] = uint32_t(j * weight);
        status = cudaMalloc(&response.offsets, offsets.size() * sizeof(uint32_t));
        if (status == cudaSuccess) status = cudaMemcpy(response.offsets, offsets.data(),
            offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        fold.term_offsets = response.offsets;
        fold.terms = input.challenges + size_t(job.first_challenge) * weight;
        fold.term_count = fold.blocks * weight;
        if (fold.onehot_k && s.ambient_degree % s.degree == 0)
            fold.onehot_shift = s.ambient_degree / s.degree;
        response.values = job.output;
        if (status == cudaSuccess) status = prepare_fold_response(&response.fold, fold);
        if (status == cudaSuccess && bounds.rice_width && fold_response_coefficients(response.fold) >= INT32_MAX)
            return cudaErrorInvalidValue;
        if (status == cudaSuccess) status = cudaMalloc(&response.success, sizeof(unsigned));
        if (status == cudaSuccess) {
            response.blocks = std::min(grid(fold_response_coefficients(response.fold)), 1024u);
            status = cudaMalloc(&response.stats, response.blocks * sizeof(ResponseStats));
        }
    }
    return status;
}

cudaError_t record_group(FoldSearchPlan& plan, const Group& group, FoldSearchRecords* records, cudaStream_t stream) {
    const auto s = group.shell.shape;
    const auto words = size_t((uint64_t(s.candidates) * s.candidate_bits + 63) / 64);
    squeeze<<<1, 32, 0, stream>>>(records, plan.message, words);
    if (group.pool) {
        filter<<<grid(size_t(s.candidates) * 32), threads, 0, stream>>>(group.shell, plan.message, group.pool, group.flags, records);
        size_t bytes = plan.scan_bytes;
        const auto status = cub::DeviceScan::ExclusiveSum(plan.scan, bytes, group.flags, group.ranks, s.candidates, stream);
        if (status != cudaSuccess) return status;
        compact<<<grid(s.candidates), threads, 0, stream>>>(s, group.pool, group.flags, group.ranks, group.output, records);
    } else {
        decode_all<<<grid(s.count), threads, 0, stream>>>(group.shell, plan.message, group.output, records);
    }
    // Probe all slices before changing trial_ok. A later response must never
    // use the successful prefix of a rejected trial.
    for (const auto& response : group.responses) {
        const auto status = record_fold_response(response.fold, response.values, response.success, stream, &records->trial_ok);
        if (status != cudaSuccess) return status;
    }
    for (size_t i = 0; i < group.responses.size(); ++i) {
        const auto& response = group.responses[i];
        const size_t count = fold_response_coefficients(response.fold);
        probe<<<response.blocks, threads, 0, stream>>>(response.values, count, response.success, group.bounds, response.stats);
        merge_stats<<<1, threads, 0, stream>>>(response.stats, response.blocks, response.success,
                                               group.bounds, group.totals + i);
    }
    check_group<<<1, 1, 0, stream>>>(group.totals, group.responses.size(), group.bounds, records);
    return cudaGetLastError();
}

} // namespace

cudaError_t append_fold_search(FoldSearchPlan** out, cudaGraph_t graph, cudaGraphNode_t before,
                               cudaGraphNode_t* after, const Duplex* transcript, unsigned work_bits,
                               unsigned grind_blocks, const FoldSearchGroup* groups, unsigned group_count,
                               FoldSearchRecords* records, uint8_t* proof, const unsigned* prior_success) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!graph || !after || !transcript || !groups || !group_count || !records || !proof || work_bits > 57 || !grind_blocks)
        return cudaErrorInvalidValue;

    std::unique_ptr<FoldSearchPlan, decltype(&free_fold_search)> plan(new (std::nothrow) FoldSearchPlan, free_fold_search);
    if (!plan) return cudaErrorMemoryAllocation;
    size_t words = 0;
    auto status = cudaSuccess;
    try {
        plan->groups.resize(group_count);
        for (unsigned i = 0; i < group_count && status == cudaSuccess; ++i)
            status = prepare_group(plan->groups[i], groups[i], plan->scan_bytes, words);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) status = cudaMalloc(&plan->message, words * sizeof(uint64_t));
    if (status == cudaSuccess && plan->scan_bytes) status = cudaMalloc(&plan->scan, plan->scan_bytes);
    if (status == cudaSuccess && work_bits > single_block_grind_bits) status = cudaMalloc(&plan->grind, sizeof(GrindWork));

    cudaGraphNode_t start{};
    cudaGraphConditionalHandle repeat{};
    if (status == cudaSuccess) status = cudaGraphConditionalHandleCreate(&repeat, graph, 0, cudaGraphCondAssignDefault);
    void* args[] = {&transcript, &prior_success, &records, &repeat};
    cudaKernelNodeParams init{};
    init.func = reinterpret_cast<void*>(begin);
    init.gridDim = init.blockDim = 1;
    init.kernelParams = args;
    if (status == cudaSuccess) status = cudaGraphAddKernelNode(&start, graph, before ? &before : nullptr, before ? 1 : 0, &init);
    cudaGraphNodeParams condition{};
    condition.type = cudaGraphNodeTypeConditional;
    condition.conditional.handle = repeat;
    condition.conditional.type = cudaGraphCondTypeWhile;
    condition.conditional.size = 1;
    if (status == cudaSuccess) status = cudaGraphAddNode(after, graph, &start, nullptr, 1, &condition);
    cudaStream_t stream{};
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaStreamBeginCaptureToGraph(
        stream, condition.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        preview<<<1, 32, 0, stream>>>(transcript, records);
        status = record_grind(&records->transcript, work_bits, grind_blocks, plan->grind,
                              &records->work_nonce, &records->work_ok, stream);
        for (const auto& group : plan->groups) {
            if (status != cudaSuccess) break;
            status = record_group(*plan, group, records, stream);
        }
        if (status == cudaSuccess) {
            finish<<<1, 1, 0, stream>>>(records, work_bits, proof, repeat);
            status = cudaGetLastError();
        }
        cudaGraph_t body{};
        const auto end = cudaStreamEndCapture(stream, &body);
        if (status == cudaSuccess) status = end;
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

cudaError_t build_fold_search(FoldSearchPlan** out, const Duplex* transcript, unsigned work_bits,
                              unsigned grind_blocks, const FoldSearchGroup* groups, unsigned group_count,
                              FoldSearchRecords* records, uint8_t* proof, const unsigned* prior_success) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    cudaGraph_t graph{};
    auto status = cudaGraphCreate(&graph, 0);
    cudaGraphNode_t last{};
    if (status == cudaSuccess) status = append_fold_search(out, graph, nullptr, &last, transcript,
        work_bits, grind_blocks, groups, group_count, records, proof, prior_success);
    if (status == cudaSuccess) status = cudaGraphInstantiate(&(*out)->executable, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (status != cudaSuccess) {
        free_fold_search(*out);
        *out = nullptr;
    }
    return status;
}

cudaError_t launch_fold_search(const FoldSearchPlan* plan, cudaStream_t stream) {
    return plan && plan->executable ? cudaGraphLaunch(plan->executable, stream) : cudaErrorInvalidValue;
}

void free_fold_search(FoldSearchPlan* plan) {
    if (!plan) return;
    if (plan->executable) cudaGraphExecDestroy(plan->executable);
    for (const auto& group : plan->groups) {
        cudaFree(const_cast<Rank*>(group.shell.binomials));
        cudaFree(group.pool);
        cudaFree(group.flags);
        cudaFree(group.ranks);
        cudaFree(group.totals);
        cudaFree(group.roots);
        for (const auto& response : group.responses) {
            free_fold_response(response.fold);
            cudaFree(response.offsets);
            cudaFree(response.success);
            cudaFree(response.stats);
        }
    }
    cudaFree(plan->message);
    cudaFree(plan->scan);
    cudaFree(plan->grind);
    delete plan;
}

} // namespace akita_cuda
