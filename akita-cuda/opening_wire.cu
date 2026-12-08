#include "opening_wire.cuh"

#include <new>
#include <vector>

namespace akita_cuda {
namespace {

__global__ void layout(const OpeningFragment* fragments, unsigned count, size_t* offsets,
                       OpeningWireRecords* output) {
    size_t offset = 0;
    output->success = 0;
    output->size = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto part = fragments[i];
        if (part.success && !*part.success) return;
        const size_t length = part.wide_length ? *part.wide_length : part.length ? *part.length : part.capacity;
        if (length > part.capacity) return;
        offsets[i] = offset;
        offset += length;
    }
    offsets[count] = offset;
    output->size = offset;
    output->success = 1;
}

__global__ void assemble(const OpeningFragment* fragments, const size_t* offsets,
                         const OpeningWireRecords* output, uint8_t* proof) {
    if (!output->success) return;
    const size_t first = offsets[blockIdx.x], last = offsets[blockIdx.x + 1];
    const auto* source = fragments[blockIdx.x].bytes;
    for (size_t i = threadIdx.x; i < last - first; i += blockDim.x)
        proof[first + i] = source[i];
}

} // namespace

struct OpeningWirePlan {
    std::vector<OpeningFragment> host;
    OpeningFragment* fragments{};
    size_t* offsets{};
    size_t capacity{};
};

cudaError_t prepare_opening_wire(OpeningWirePlan** result, const OpeningFragment* parts, unsigned count,
                                 cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!parts || !count || count > INT32_MAX) return cudaErrorInvalidValue;
    size_t capacity = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto& part = parts[i];
        if (!part.bytes || !part.capacity || (part.length && part.wide_length) || part.capacity > SIZE_MAX - capacity)
            return cudaErrorInvalidValue;
        capacity += part.capacity;
    }
    auto* plan = new (std::nothrow) OpeningWirePlan;
    if (!plan) return cudaErrorMemoryAllocation;
    try {
        plan->host.assign(parts, parts + count);
    } catch (const std::bad_alloc&) {
        free_opening_wire(plan);
        return cudaErrorMemoryAllocation;
    }
    plan->capacity = capacity;
    auto status = cudaMalloc(&plan->fragments, size_t(count) * sizeof(OpeningFragment));
    if (status == cudaSuccess) status = cudaMalloc(&plan->offsets, (size_t(count) + 1) * sizeof(size_t));
    if (status == cudaSuccess) status = cudaMemcpyAsync(plan->fragments, plan->host.data(),
        size_t(count) * sizeof(OpeningFragment), cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) *result = plan;
    else free_opening_wire(plan);
    return status;
}

size_t opening_wire_capacity(const OpeningWirePlan* plan) { return plan ? plan->capacity : 0; }

cudaError_t record_opening_wire(const OpeningWirePlan* plan, uint8_t* proof, size_t capacity,
                                OpeningWireRecords* output, cudaStream_t stream) {
    if (!plan || !proof || !output || capacity < plan->capacity) return cudaErrorInvalidValue;
    const auto destination = reinterpret_cast<uintptr_t>(proof);
    for (const auto& part : plan->host) {
        const auto source = reinterpret_cast<uintptr_t>(part.bytes);
        if (source <= destination ? destination - source < part.capacity : source - destination < plan->capacity)
            return cudaErrorInvalidValue;
    }
    const unsigned count = unsigned(plan->host.size());
    layout<<<1, 1, 0, stream>>>(plan->fragments, count, plan->offsets, output);
    assemble<<<count, 128, 0, stream>>>(plan->fragments, plan->offsets, output, proof);
    return cudaGetLastError();
}

void free_opening_wire(OpeningWirePlan* plan) {
    if (!plan) return;
    if (plan->fragments) cudaFree(plan->fragments);
    if (plan->offsets) cudaFree(plan->offsets);
    delete plan;
}

} // namespace akita_cuda
