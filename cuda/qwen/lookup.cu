#include "lookup.cuh"

#include <algorithm>
#include <new>

namespace qwen_cuda {
namespace {

constexpr unsigned stripes = 16;
constexpr unsigned threads = 128;

struct Buffers {
    Ext *bins, *histogram, *table, *terminal, *claim;
    void* product;
};

Buffers buffers(void* raw, unsigned count) {
    const size_t matrix = size_t(count) * stripes;
    auto* start = static_cast<Ext*>(raw);
    return {start, start + matrix, start + matrix + count,
            start + matrix + 2 * count, start + matrix + 2 * count + 2,
            start + matrix + 2 * count + 3};
}

__device__ void atomic_field(uint64_t* pointer, uint64_t value) {
    auto* dst = reinterpret_cast<unsigned long long*>(pointer);
    auto old = atomicCAS(dst, 0, 0);
    for (;;) {
        const auto seen = atomicCAS(dst, old, akita_cuda::add(old, value));
        if (old == seen) return;
        old = seen;
    }
}

__device__ Ext sum_peers(Ext value, unsigned peers, unsigned lane) {
    const unsigned rank = __popc(peers & ((1u << lane) - 1));
    const unsigned count = __popc(peers);
    for (unsigned step = 1; step < count; step *= 2) {
        const bool other = rank + step < count;
        const unsigned ordinal = (other ? rank + step : rank) + 1;
        unsigned from;
        asm("fns.b32 %0, %1, 0, %2;" : "=r"(from) : "r"(peers), "r"(ordinal));
        const Ext next{__shfl_sync(peers, value.c0, from), __shfl_sync(peers, value.c1, from)};
        if (other) value = value + next;
    }
    return value;
}

__global__ void accumulate(LookupAddressInput in, Ext* bins, unsigned entries, unsigned* valid) {
    const unsigned lane = threadIdx.x % 32;
    bins += (blockIdx.x % stripes) * entries;
    const size_t columns = in.live;
    for (size_t base = size_t(blockIdx.x) * threads; base < in.live;
         base += size_t(gridDim.x) * threads) {
        const size_t i = base + threadIdx.x;
        unsigned key = entries;
        if (i < columns) {
            key = 0;
            bool canonical = true;
            for (unsigned j = 0; j < in.chunks; ++j) {
                const unsigned digit = in.keys[j * columns + i];
                canonical &= digit < 16;
                key |= digit << (4 * j);
            }
            if (!canonical || key >= in.table_entries) {
                atomicAnd(valid, 0);
                key = entries;
            }
        }
        const unsigned peers = __match_any_sync(0xffffffff, key);
        if (key == entries) continue;
        const Ext weight = in.low_weights[i % in.low_count] * in.high_weights[i / in.low_count];
        const Ext value = sum_peers(weight, peers, lane);
        if ((peers & ((1u << lane) - 1)) == 0) {
            atomic_field(&bins[key].c0, value.c0);
            atomic_field(&bins[key].c1, value.c1);
        }
    }
}

__global__ void finish(LookupAddressInput in, Buffers out, unsigned entries) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    Ext weight = i ? Ext{} : *in.padding;
    for (unsigned j = 0; j < stripes; ++j) weight = weight + out.bins[j * entries + i];
    Ext table = *in.tag;
    if (i < in.table_entries) {
        const int64_t signed_value = in.table[i];
        table = {signed_value < 0 ? akita_cuda::modulus - uint64_t(-signed_value) : uint64_t(signed_value), 0};
    }
    out.histogram[i] = weight;
    out.table[i] = table + *in.gamma * Ext{i, 0};
    if (!i) *out.claim = *in.output + *in.gamma * *in.address + *in.padding * table;
}

__global__ void export_table(const Ext* values, Ext* table) { *table = values[1]; }

} // namespace

struct LookupAddressPlan {
    LookupAddressInput input;
    LookupAddressOutput output;
    Buffers buffers;
    ProductPlan* product{};
    Term* term{};
    unsigned entries;

    ~LookupAddressPlan() { free_product(product); if (term) cudaFree(term); }
};

size_t lookup_address_workspace_bytes(unsigned chunks) {
    if (!chunks || chunks > 4) return 0;
    const unsigned entries = 1u << (4 * chunks);
    const Column dummy[2]{{nullptr, &zero, {}}, {nullptr, &one, {}}};
    return (size_t(entries) * (stripes + 2) + 3) * sizeof(Ext) +
        product_workspace_bytes({4 * chunks, 4 * chunks, 2, 1}, dummy);
}

cudaError_t prepare_lookup_address(LookupAddressPlan** out, LookupAddressInput input,
                                   LookupAddressOutput output, void* workspace, size_t bytes) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    const auto needed = lookup_address_workspace_bytes(input.chunks);
    if (!needed || !workspace || uintptr_t(workspace) % alignof(Ext) || bytes < needed || !input.live || !input.low_count ||
        !input.keys || !input.table || !input.low_weights || !input.high_weights || !input.padding ||
        !input.output || !input.address || !input.gamma || !input.tag || !input.transcript ||
        !output.proof || !output.point || !output.table_value || !output.claim || !output.valid) return cudaErrorInvalidValue;
    const unsigned entries = 1u << (4 * input.chunks);
    if (!input.table_entries || input.table_entries > entries) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) LookupAddressPlan{input, output, buffers(workspace, entries), nullptr, nullptr, entries};
    if (!plan) return cudaErrorMemoryAllocation;
    const Term term{one, 0, 1};
    auto status = cudaMalloc(&plan->term, sizeof(Term));
    if (status == cudaSuccess) status = cudaMemcpy(plan->term, &term, sizeof(Term), cudaMemcpyHostToDevice);
    auto& b = plan->buffers;
    if (status == cudaSuccess) {
        const Column columns[]{{nullptr, b.histogram, {}}, {nullptr, b.table, {}}};
        const size_t begin = (size_t(entries) * (stripes + 2) + 3) * sizeof(Ext);
        status = prepare_product(&plan->product, {4 * input.chunks, 4 * input.chunks, 2, 1},
            {columns, plan->term, nullptr, b.claim, input.transcript},
            {output.proof, output.point, b.terminal, output.claim, output.valid, false}, b.product, bytes - begin);
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t record_lookup_address(const LookupAddressPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto& p = *plan;
    auto status = cudaMemsetAsync(p.buffers.bins, 0, size_t(p.entries) * stripes * sizeof(Ext), stream);
    if (status != cudaSuccess) return status;
    const unsigned blocks = unsigned(std::min<size_t>((p.input.live + threads - 1) / threads, 4096));
    accumulate<<<blocks, threads, 0, stream>>>(p.input, p.buffers.bins, p.entries, p.output.valid);
    finish<<<(p.entries + threads - 1) / threads, threads, 0, stream>>>(p.input, p.buffers, p.entries);
    status = record_product(p.product, stream);
    if (status != cudaSuccess) return status;
    export_table<<<1, 1, 0, stream>>>(p.buffers.terminal, p.output.table_value);
    return cudaPeekAtLastError();
}

void free_lookup_address(LookupAddressPlan* plan) { delete plan; }

} // namespace qwen_cuda
