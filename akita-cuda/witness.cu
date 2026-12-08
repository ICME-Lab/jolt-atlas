#include "witness.cuh"
#include "commitment_math.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, max_blocks = 1024;

struct Segment : WitnessSegment { CommitDecomposition decomposition; };

struct PackedSource {
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    unsigned indirect_digits{};
};

__device__ int digit(const Segment& s, size_t i) {
    i -= s.offset;
    if (s.encoding == WitnessEncoding::CanonicalRows || s.encoding == WitnessEncoding::CenteredRows) {
        const size_t stride = size_t(s.row_width) * s.digit_planes;
        const size_t row = i / stride, local = i % stride;
        const size_t coefficient = row * s.row_width + local % s.row_width;
        uint64_t value;
        if (s.encoding == WitnessEncoding::CenteredRows) {
            const int64_t x = static_cast<const int64_t*>(s.source)[coefficient];
            value = x < 0 ? modulus - (uint64_t{0} - uint64_t(x)) : uint64_t(x);
        } else {
            value = static_cast<const uint64_t*>(s.source)[coefficient];
        }
        return commit_digit(value, local / s.row_width, s.decomposition);
    }
    if (i >= s.source_count) return 0;
    const auto* packed = static_cast<const uint8_t*>(s.source);
    if (s.encoding == WitnessEncoding::NegativeBinary) return -int(packed[i / 8] >> (i % 8) & 1);
    return read_digit(PackedSource{packed, s.source_count, s.source_bits}, i);
}

__global__ void pack(const Segment* segments, unsigned count, size_t live, unsigned bits, size_t bytes,
                     uint8_t* out) {
    for (size_t byte = size_t(blockIdx.x) * blockDim.x + threadIdx.x; byte < bytes;
         byte += gridDim.x * blockDim.x) {
        const size_t start = byte * 8;
        const unsigned leading = start % bits;
        size_t i = start / bits;
        unsigned lo = 0, hi = count;
        // Find the segment that covers the first digit in the byte or follows it.
        while (lo < hi) {
            const unsigned mid = lo + (hi - lo) / 2;
            const auto& s = segments[mid];
            if (s.offset + s.length <= i) lo = mid + 1;
            else hi = mid;
        }
        unsigned value = 0;
        const unsigned mask = (1u << bits) - 1;
        for (unsigned shift = 0; shift < 8 + leading && i < live; shift += bits, ++i) {
            while (lo < count && segments[lo].offset + segments[lo].length <= i) ++lo;
            if (lo < count && segments[lo].offset <= i)
                value |= (unsigned(digit(segments[lo], i)) & mask) << shift;
        }
        out[byte] = uint8_t(value >> leading);
    }
}

} // namespace

struct WitnessPlan {
    std::vector<Segment> host;
    Segment* segments{};
    size_t live, bytes;
    unsigned bits;
};

cudaError_t prepare_witness(WitnessPlan** result, const WitnessSegment* segments, unsigned count,
                            size_t live, unsigned bits, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if ((!segments && count) || !live || !bits || bits > 8 ||
        live > (SIZE_MAX - 7) / bits) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) WitnessPlan{{}, nullptr, live, (live * bits + 7) / 8, bits};
    if (!plan) return cudaErrorMemoryAllocation;
    try {
        plan->host.reserve(count);
        size_t end = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto& s = segments[i];
            const auto stride = size_t(s.row_width) * s.digit_planes;
            const bool rows = s.encoding == WitnessEncoding::CanonicalRows || s.encoding == WitnessEncoding::CenteredRows;
            if (!s.source || !s.length || s.offset < end || s.offset > live || s.length > live - s.offset ||
                (rows &&
                 (!stride || !s.source_bits || s.source_bits > bits ||
                  s.digit_planes > (64 + s.source_bits - 1) / s.source_bits ||
                  s.length % stride || s.source_count != s.length / s.digit_planes)) ||
                (s.encoding == WitnessEncoding::NegativeBinary && s.source_count > s.length) ||
                (s.encoding == WitnessEncoding::PackedSigned &&
                 (!s.source_bits || s.source_bits > bits || s.source_count > s.length)) ||
                (!rows && s.encoding != WitnessEncoding::NegativeBinary &&
                 s.encoding != WitnessEncoding::PackedSigned)) {
                free_witness(plan);
                return cudaErrorInvalidValue;
            }
            plan->host.push_back({s, rows
                ? commit_decomposition(s.digit_planes, s.source_bits) : CommitDecomposition{}});
            end = s.offset + s.length;
        }
    } catch (const std::bad_alloc&) {
        free_witness(plan);
        return cudaErrorMemoryAllocation;
    }
    auto status = cudaSuccess;
    if (count) {
        const size_t bytes = count * sizeof(Segment);
        status = cudaMalloc(&plan->segments, bytes);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(plan->segments, plan->host.data(), bytes, cudaMemcpyHostToDevice, stream);
    }
    if (status == cudaSuccess) *result = plan;
    else free_witness(plan);
    return status;
}

size_t witness_bytes(const WitnessPlan* plan) { return plan ? plan->bytes : 0; }
size_t witness_digits(const WitnessPlan* plan) { return plan ? plan->live : 0; }
unsigned witness_digit_bits(const WitnessPlan* plan) { return plan ? plan->bits : 0; }

cudaError_t record_witness(const WitnessPlan* plan, uint8_t* packed, size_t capacity, cudaStream_t stream) {
    if (!plan || !packed || capacity < plan->bytes) return cudaErrorInvalidValue;
    const unsigned blocks = unsigned(std::min<size_t>(max_blocks, (plan->bytes + threads - 1) / threads));
    pack<<<blocks, threads, 0, stream>>>(plan->segments, unsigned(plan->host.size()), plan->live,
                                        plan->bits, plan->bytes, packed);
    return cudaGetLastError();
}

void free_witness(WitnessPlan* plan) {
    if (!plan) return;
    if (plan->segments) cudaFree(plan->segments);
    delete plan;
}

} // namespace akita_cuda
