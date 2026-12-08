#include "sumcheck.cuh"
#include "workspace.cuh"

#include <array>
#include <list>
#include <memory>
#include <new>

namespace akita_cuda {

// Each invocation copies only the compact inputs it needs. The packed witness
// allocation can be used by every Stage 1 substage and Stage 2 of a fold.
struct Device {
    std::array<void*, 16> allocations{};
    unsigned cursor = 0;
    cudaError_t status = cudaSuccess;

    ~Device() {
        for (void* allocation : allocations) scratch_release(allocation);
    }

    void reset() {
        cursor = 0;
        status = cudaSuccess;
    }

    template <typename T>
    T* allocate(size_t count) {
        if (!count || status != cudaSuccess) return nullptr;
        if (cursor == allocations.size()) {
            status = cudaErrorMemoryAllocation;
            return nullptr;
        }
        void*& slot = allocations[cursor++];
        if (!slot) status = scratch_allocate(&slot, count * sizeof(T));
        return static_cast<T*>(slot);
    }

    template <typename T>
    const T* copy(const T* host, size_t count) {
        if (!host) return nullptr;
        T* device = allocate<T>(count);
        if (device) status = cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice);
        return device;
    }
};

using Shape = std::array<size_t, 20>;
using Support = std::array<uint8_t, 32>;

struct CachedGraph {
    int device;
    Shape shape;
    Support support;
    Device memory;
    Stage1Plan* direct{};
    Stage1TreePlan* tree{};
    Stage2Plan* relation{};
    size_t bytes{};

    CachedGraph(int d, Shape key, Support identity) : device(d), shape(key), support(identity) {}
    ~CachedGraph() {
        free_stage1(direct);
        free_stage1_tree(tree);
        free_stage2(relation);
    }
};

// CUDA's device selection is thread-local. Keep the cached graph and its
// mutable input slots on the proof thread, with a bounded LRU per thread.
struct GraphCache {
    std::list<std::unique_ptr<CachedGraph>> entries;
    size_t bytes = 0;

    void erase(decltype(entries)::iterator it) {
        bytes -= (*it)->bytes;
        entries.erase(it);
    }

    template <typename Run>
    cudaError_t run(Shape shape, const uint8_t* identity, bool reuse, Run run_graph) {
        int device;
        auto status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        Support support{};
        if (identity) std::copy_n(identity, support.size(), support.begin());
        const auto match = reuse ? std::find_if(entries.begin(), entries.end(), [&](const auto& graph) {
            return graph->device == device && graph->shape == shape && graph->support == support;
        }) : entries.end();
        if (match != entries.end()) {
            status = run_graph(**match);
            if (status == cudaSuccess) entries.splice(entries.begin(), entries, match);
            else {
                cudaStreamSynchronize(nullptr);
                erase(match);
            }
            return status;
        }
        for (unsigned attempt = 0; attempt < 2; ++attempt) {
            const size_t start = scratch_requested;
            auto graph = std::make_unique<CachedGraph>(device, shape, support);
            status = run_graph(*graph);
            if (status == cudaSuccess) {
                constexpr size_t capacity = size_t{512} << 20;
                constexpr size_t max_entries = 24;
                graph->bytes = scratch_requested - start;
                if (reuse && graph->bytes <= capacity) {
                    while (bytes + graph->bytes > capacity || entries.size() >= max_entries) {
                        erase(std::prev(entries.end()));
                    }
                    entries.push_front(std::move(graph));
                    bytes += entries.front()->bytes;
                }
                return cudaSuccess;
            }
            if (status != cudaErrorMemoryAllocation) {
                cudaStreamSynchronize(nullptr);
                return status;
            }
            const auto pending = consume_allocation_error();
            const auto synchronized = cudaStreamSynchronize(nullptr);
            if (pending != cudaSuccess) return pending;
            if (synchronized != cudaSuccess) return synchronized;
            if (entries.empty() || attempt != 0) return status;
            entries.clear();
            bytes = 0;
        }
        return status;
    }
};

static thread_local GraphCache cache;

static_assert(sizeof(Ext) == 16 && sizeof(Duplex) == 208);
static_assert(sizeof(Stage1TreeInput) == 128 && sizeof(Stage2Input) == 168);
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

struct Stage1Control {
    const uint8_t* digits;
    Duplex transcript;
    Ext equality[32];
    Ext claim;
    Ext nodes[32 * 8];
    Ext parent_weights[2];
    Ext leaf[5];
    Ext range_claim;
    Ext merge;
    alignas(16) const Ext* response;
};

struct Stage2Control {
    const uint8_t* digits;
    Duplex transcript;
    Ext equality[32];
    Ext claim;
    Ext gamma;
};

static cudaError_t stage1(CachedGraph& graph, Stage1TreeInput in, HostResult* result) {
    auto& witness = in.witness;
    auto& memory = graph.memory;
    memory.reset();
    const bool direct = !in.leaf_polynomial && !in.arity;
    const bool norm = in.norm_response != nullptr;
    const unsigned degree = norm ? 5 : (in.arity ? in.arity : (witness.basis == 4 ? 2 : 4));
    Stage1Control host{};
    host.digits = witness.digits;
    host.transcript = *witness.transcript;
    std::copy_n(witness.equality_point, witness.variables, host.equality);
    if (!direct) {
        host.claim = *in.claim;
        if (in.arity) {
            std::copy_n(in.class_nodes, witness.basis / 2 * in.lanes, host.nodes);
            std::copy_n(in.parent_weights, in.lanes / in.arity, host.parent_weights);
        } else {
            std::copy_n(in.leaf_polynomial, (witness.basis == 4 ? 2 : 4) + 1, host.leaf);
        }
        if (norm) {
            host.range_claim = *in.norm_range_claim;
            host.merge = *in.norm_merge;
            host.response = in.norm_response;
        }
    }
    const auto* control = memory.copy(&host, 1);
    if (!control) return memory.status;
    witness.digits = reinterpret_cast<const uint8_t*>(&control->digits);
    witness.indirect_digits = 1;
    witness.equality_point = control->equality;
    witness.transcript = &control->transcript;
    if (!direct) {
        in.claim = &control->claim;
        if (in.arity) {
            in.class_nodes = control->nodes;
            in.parent_weights = control->parent_weights;
        } else {
            in.leaf_polynomial = control->leaf;
        }
        if (norm) {
            in.norm_response = reinterpret_cast<const Ext*>(&control->response);
            in.indirect_norm = 1;
            in.norm_range_claim = &control->range_claim;
            in.norm_merge = &control->merge;
        }
    }
    auto* out = memory.allocate<Output>(1);
    if (memory.status != cudaSuccess) return memory.status;
    cudaError_t status = cudaSuccess;
    if (direct) {
        if (!graph.direct) status = build_stage1(&graph.direct, witness, {out->messages.range,
            out->challenges, out->terminal, &out->claim, &out->checkpoint, &out->success});
        if (status == cudaSuccess) status = launch_stage1(graph.direct, nullptr);
    } else {
        if (!graph.tree) status = build_stage1_tree(&graph.tree, in, {out->messages.range,
            out->challenges, out->terminal, &out->claim, &out->checkpoint, &out->success,
            norm ? out->messages.norm : nullptr, norm ? &out->norm : nullptr});
        if (status == cudaSuccess) status = launch_stage1_tree(graph.tree, nullptr);
    }
    if (status == cudaSuccess) status = copy_result(result, out, witness.variables, degree, norm, false,
                                                    direct ? 1 : in.lanes);
    return status;
}

extern "C" unsigned akita_cuda_stage1(const Stage1TreeInput* host, HostResult* result) {
    const auto& in = *host;
    const auto& witness = in.witness;
    if (!witness.variables || witness.variables > 32 || (witness.live_digits && !witness.digits) ||
        witness.basis < 4 || witness.basis > 64 || witness.indirect_digits ||
        !witness.transcript || !witness.equality_point) return cudaErrorInvalidValue;
    const bool direct = !in.leaf_polynomial && !in.arity;
    if (!direct && !in.claim) return cudaErrorInvalidValue;
    if (in.arity && (!in.class_nodes || !in.parent_weights || !in.lanes || in.lanes > 8 ||
        (in.arity != 2 && in.arity != 4) || in.lanes / in.arity > 2)) return cudaErrorInvalidValue;
    if (in.indirect_norm) return cudaErrorInvalidValue;
    if (in.norm_response && (direct || in.arity || !in.norm_range_claim || !in.norm_merge ||
        !in.norm_response_len)) return cudaErrorInvalidValue;
    const Shape shape{1, witness.variables, witness.live_digits, witness.digit_bits, witness.basis,
                      in.lanes, in.arity, in.norm_response_len, bool(in.norm_response), bool(in.leaf_polynomial),
                      bool(in.claim), bool(in.class_nodes), bool(in.parent_weights), bool(in.norm_range_claim),
                      bool(in.norm_merge), bool(witness.equality_point), bool(witness.transcript)};
    try {
        return cache.run(shape, nullptr, true, [&](CachedGraph& graph) { return stage1(graph, in, result); });
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

static cudaError_t stage2(CachedGraph& graph, Stage2Input in, size_t trace_terms, HostResult* result) {
    auto& memory = graph.memory;
    memory.reset();
    Stage2Control host{};
    host.digits = in.digits;
    host.transcript = *in.transcript;
    std::copy_n(in.equality_point, in.variables, host.equality);
    host.claim = *in.input_claim;
    host.gamma = *in.gamma;
    const auto* control = memory.copy(&host, 1);
    if (!control) return memory.status;
    in.digits = reinterpret_cast<const uint8_t*>(&control->digits);
    in.indirect_digits = 1;
    in.equality_point = control->equality;
    in.transcript = &control->transcript;
    in.input_claim = &control->claim;
    in.gamma = &control->gamma;
    const size_t linear_count = in.linear_weight_live ? in.linear_weight_live : size_t{1} << in.variables;
    in.linear_weight = memory.copy(in.linear_weight, linear_count);
    in.coefficients = memory.copy(in.coefficients, size_t{1} << in.coefficient_bits);
    in.lanes = memory.copy(in.lanes, size_t{1} << (in.variables - in.coefficient_bits));
    in.sparse_weights = memory.copy(in.sparse_weights, in.sparse_count);
    in.trace.sources = memory.copy(in.trace.sources, size_t(in.trace.source_lanes) << in.trace.coefficient_bits);
    in.trace.offsets = memory.copy(in.trace.offsets, size_t(in.trace.live_lanes) + 1);
    in.trace.terms = memory.copy(in.trace.terms, trace_terms);
    auto* out = memory.allocate<Output>(1);
    if (memory.status != cudaSuccess) return memory.status;
    auto status = cudaSuccess;
    if (!graph.relation) status = build_stage2(&graph.relation, in, {out->messages.relation, out->challenges,
        out->terminal, &out->claim, &out->checkpoint, &out->success});
    if (status == cudaSuccess) status = launch_stage2(graph.relation, nullptr);
    if (status == cudaSuccess) status = copy_result(result, out, in.variables, 3, false, true, 1);
    return status;
}

extern "C" unsigned akita_cuda_stage2(const Stage2Input* host, size_t trace_terms, HostResult* result) {
    const auto& in = *host;
    if (!in.variables || in.variables > 32 || in.coefficient_bits > in.variables ||
        in.trace.coefficient_bits > in.variables || in.indirect_digits || (in.live_digits && !in.digits) ||
        (in.sparse_count && !in.sparse_indices) ||
        (in.linear_weight_live && (!in.linear_weight || in.linear_weight_live > (size_t{1} << in.variables))))
        return cudaErrorInvalidValue;
    const Shape shape{2, in.variables, in.live_digits, in.digit_bits, bool(in.linear_weight),
                      bool(in.coefficients), bool(in.lanes), in.coefficient_bits, in.sparse_count,
                      bool(in.sparse_weights), in.trace.source_lanes, in.trace.live_lanes,
                      in.trace.coefficient_bits, trace_terms, bool(in.trace.sources), bool(in.trace.offsets),
                      bool(in.trace.terms), bool(in.equality_point), bool(in.transcript), in.linear_weight_live};
    if (!in.input_claim || !in.gamma || !in.transcript || !in.equality_point) return cudaErrorInvalidValue;
    try {
        return cache.run(shape, in.sparse_identity, !in.sparse_count || in.sparse_identity,
                         [&](CachedGraph& graph) { return stage2(graph, in, trace_terms, result); });
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

}  // namespace akita_cuda
