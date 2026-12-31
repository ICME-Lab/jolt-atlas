#include "ring_weights.cuh"
#include "kernel_common.cuh"

#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr Ext one{1, 0};

__global__ void powers(const WitnessBindingRecords* binding, unsigned count, Ext* result) {
    if (!binding->success) return;
    __shared__ Ext squares[32];
    if (!threadIdx.x) {
        auto x = binding->alpha;
        for (auto& item : squares) {
            item = x;
            x = square(x);
        }
    }
    __syncthreads();
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        auto value = one;
        for (unsigned bit = 0, index = unsigned(i); index; index >>= 1, ++bit)
            if (index & 1) value = value * squares[bit];
        result[i] = value;
    }
}

__global__ void rows(const WitnessBindingRecords* binding, unsigned count, unsigned bits, Ext* result) {
    if (!binding->success) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        result[i] = eq_table(binding->tau1, bits, i);
}

__global__ void compile(RingWeightTable table, const Ext* alpha, unsigned alpha_count,
                         const Ext* equality, unsigned row_count, WitnessBindingRecords* binding) {
    if (!atomicAdd(&binding->success, 0u)) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < table.output_count; i += size_t(gridDim.x) * blockDim.x) {
        const unsigned start = table.offsets[i], end = table.offsets[i + 1];
        if (start > end || end > table.term_count || (!i && start) || (i + 1 == table.output_count && end != table.term_count)) {
            atomicExch(&binding->success, 0u);
            continue;
        }
        Ext value{};
        for (unsigned t = start; t < end; ++t) {
            const auto term = table.terms[t];
            if ((term.row != unit_weight && term.row >= row_count) || term.power >= alpha_count ||
                (term.factor != unit_weight && term.factor >= table.factor_count)) {
                atomicExch(&binding->success, 0u);
                break;
            }
            auto contribution = term.scalar * alpha[term.power];
            if (term.row != unit_weight) contribution = contribution * equality[term.row];
            if (term.factor != unit_weight) contribution = contribution * table.factors[term.factor];
            value = value + contribution;
        }
        table.output[i] = value;
    }
}

unsigned grid(unsigned count) {
    const unsigned blocks = (count - 1) / threads + 1;
    return blocks > 1024 ? 1024 : blocks;
}

} // namespace

struct RingWeightPlan {
    std::vector<RingWeightTable> tables;
    Ext* alpha{}, *equality{};
    unsigned alpha_count, row_count, row_bits;
};

cudaError_t prepare_ring_weights(RingWeightPlan** out, const RingWeightTable* tables, unsigned table_count,
                                 unsigned alpha_count, unsigned row_count, unsigned row_bits) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!tables || !table_count || !alpha_count || !row_count || row_bits > 32 || row_count > (uint64_t{1} << row_bits))
        return cudaErrorInvalidValue;
    for (unsigned i = 0; i < table_count; ++i) {
        const auto& table = tables[i];
        if (!table.output_count || !table.output || !table.offsets || (table.term_count && !table.terms) ||
            (table.factor_count && !table.factors)) return cudaErrorInvalidValue;
    }
    auto* plan = new (std::nothrow) RingWeightPlan{{}, nullptr, nullptr, alpha_count, row_count, row_bits};
    if (!plan) return cudaErrorMemoryAllocation;
    try {
        plan->tables.assign(tables, tables + table_count);
    } catch (const std::bad_alloc&) {
        delete plan;
        return cudaErrorMemoryAllocation;
    }
    auto status = cudaMalloc(&plan->alpha, size_t(alpha_count) * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->equality, size_t(row_count) * sizeof(Ext));
    if (status == cudaSuccess) *out = plan;
    else free_ring_weights(plan);
    return status;
}

cudaError_t record_ring_weights(const RingWeightPlan* plan, WitnessBindingRecords* binding, cudaStream_t stream) {
    if (!plan || !binding) return cudaErrorInvalidValue;
    powers<<<grid(plan->alpha_count), threads, 0, stream>>>(binding, plan->alpha_count, plan->alpha);
    rows<<<grid(plan->row_count), threads, 0, stream>>>(binding, plan->row_count, plan->row_bits, plan->equality);
    for (const auto& table : plan->tables) {
        compile<<<grid(table.output_count), threads, 0, stream>>>(table, plan->alpha, plan->alpha_count,
            plan->equality, plan->row_count, binding);
    }
    return cudaGetLastError();
}

void free_ring_weights(RingWeightPlan* plan) {
    if (!plan) return;
    cudaFree(plan->alpha);
    cudaFree(plan->equality);
    delete plan;
}

} // namespace akita_cuda
