#include "inner_quotient.cuh"
#include "fp64.cuh"

#include <algorithm>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, blocks_per_part = 32;

__global__ void multiply_high(const uint64_t* images, const FoldTerm* challenges, unsigned blocks,
                               unsigned weight, unsigned degree, size_t row_coefficients,
                               uint64_t* partials) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= row_coefficients) return;
    const size_t row_base = i - i % degree;
    const unsigned coefficient = i % degree;
    const unsigned begin = blockIdx.y * blocks_per_part, end = min(blocks, begin + blocks_per_part);
    uint64_t sum = 0;
    for (unsigned b = begin; b < end; ++b) {
        const auto* terms = challenges + size_t(b) * weight;
        const auto* row = images + size_t(b) * row_coefficients + row_base;
        for (unsigned j = 0; j < weight; ++j) {
            const auto term = terms[j];
            if (term.position <= coefficient) continue;
            auto value = row[coefficient + degree - term.position];
            if (term.coefficient == 2 || term.coefficient == -2) value = add(value, value);
            sum = term.coefficient > 0 ? add(sum, value) : sub(sum, value);
        }
    }
    partials[size_t(blockIdx.y) * row_coefficients + i] = sum;
}

__global__ void subtract_product(const uint64_t* partials, unsigned parts, size_t count, uint64_t* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t sum = 0;
    for (unsigned part = 0; part < parts; ++part) sum = add(sum, partials[size_t(part) * count + i]);
    output[i] = sub(sum, output[i]);
}

} // namespace

struct InnerQuotientPlan {
    RingProductPlan* az{};
    uint64_t* partials{};
    size_t count;
    unsigned blocks, degree, weight, parts;
};

cudaError_t prepare_inner_quotient(InnerQuotientPlan** out, CommitmentMatrix matrix, unsigned blocks,
                                    unsigned z_bound, unsigned weight, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!blocks || !weight || weight > matrix.degree || !z_bound) return cudaErrorInvalidValue;
    const unsigned parts = (blocks - 1) / blocks_per_part + 1;
    const size_t elements = size_t(matrix.rows) * matrix.degree;
    if (!elements || parts > 65535 || elements > SIZE_MAX / sizeof(uint64_t) / parts)
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) InnerQuotientPlan{nullptr, nullptr, elements, blocks, matrix.degree, weight, parts};
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = prepare_ring_product(&plan->az, matrix, z_bound, RingProduct::Quotient, stream);
    if (status == cudaSuccess) status = cudaMalloc(&plan->partials, elements * parts * sizeof(uint64_t));
    if (status == cudaSuccess) *out = plan;
    else free_inner_quotient(plan);
    return status;
}

cudaError_t record_inner_quotient(const InnerQuotientPlan* plan, const uint64_t* inner_image,
                                  const FoldTerm* challenges, const int64_t* response,
                                  uint64_t* quotient, cudaStream_t stream) {
    if (!plan || !inner_image || !challenges || !response || !quotient) return cudaErrorInvalidValue;
    auto status = record_ring_product(plan->az, response, quotient, stream);
    if (status != cudaSuccess) return status;
    const unsigned grid = unsigned((plan->count - 1) / threads + 1);
    multiply_high<<<dim3(grid, plan->parts), threads, 0, stream>>>(inner_image, challenges, plan->blocks,
        plan->weight, plan->degree, plan->count, plan->partials);
    subtract_product<<<grid, threads, 0, stream>>>(plan->partials, plan->parts, plan->count, quotient);
    return cudaGetLastError();
}

void free_inner_quotient(InnerQuotientPlan* plan) {
    if (!plan) return;
    free_ring_product(plan->az);
    cudaFree(plan->partials);
    delete plan;
}

} // namespace akita_cuda
