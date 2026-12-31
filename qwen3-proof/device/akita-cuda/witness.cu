#include "witness.cuh"
#include "commitment_math.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, max_blocks = 1024;

struct Segment : WitnessSegment {
    CommitDecomposition decomposition;
    uint64_t positive_limit, negative_limit;
};

struct PackedSource {
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    unsigned indirect_digits{};
};

__device__ int digit(const Segment& s, size_t i, unsigned* success) {
    i -= s.offset;
    if (s.encoding == WitnessEncoding::CanonicalRows || s.encoding == WitnessEncoding::CenteredRows) {
        const size_t stride = size_t(s.row_width) * s.digit_planes;
        const size_t row = i / stride, local = i % stride;
        const size_t coefficient = row * s.row_width + local % s.row_width;
        uint64_t value;
        bool valid = true;
        bool negative;
        uint64_t magnitude;
        if (s.encoding == WitnessEncoding::CenteredRows) {
            const int64_t x = static_cast<const int64_t*>(s.source)[coefficient];
            negative = x < 0;
            magnitude = negative ? uint64_t{0} - uint64_t(x) : uint64_t(x);
            valid = x >= INT32_MIN && x <= INT32_MAX;
            value = negative ? modulus - magnitude : magnitude;
        } else {
            value = static_cast<const uint64_t*>(s.source)[coefficient];
            valid = value < modulus;
            negative = value > s.decomposition.threshold;
            magnitude = negative ? modulus - value : value;
        }
        const unsigned plane = unsigned(local / s.row_width);
        if (plane + 1 == s.digit_planes && (!valid || magnitude > (negative ? s.negative_limit : s.positive_limit)))
            atomicExch(success, 0u);
        return commit_digit(value, plane, s.decomposition);
    }
    if (i >= s.source_count) return 0;
    if (s.encoding == WitnessEncoding::SignedDigits) {
        const int value = static_cast<const int8_t*>(s.source)[i];
        const int half = 1 << (s.source_bits - 1);
        if (value < -half || value >= half) atomicExch(success, 0u);
        return value;
    }
    const auto* packed = static_cast<const uint8_t*>(s.source);
    if (s.encoding == WitnessEncoding::NegativeBinary) return -int(packed[i / 8] >> (i % 8) & 1);
    return read_digit(PackedSource{packed, s.source_count, s.source_bits}, i);
}

__global__ void begin(unsigned* success) { *success = 1; }

__global__ void pack(const Segment* segments, unsigned count, size_t live, unsigned bits, size_t bytes,
                     uint8_t* out, unsigned* success) {
    // Eight digits start on a byte boundary for every supported digit width.
    // Each thread decodes its digits once and owns all of their output bytes.
    const size_t groups = (live + 7) / 8;
    for (size_t group = size_t(blockIdx.x) * blockDim.x + threadIdx.x; group < groups;
         group += gridDim.x * blockDim.x) {
        size_t i = group * 8;
        const size_t byte = group * bits;
        unsigned lo = 0, hi = count;
        // Find the segment that covers the first digit in the byte or follows it.
        while (lo < hi) {
            const unsigned mid = lo + (hi - lo) / 2;
            const auto& s = segments[mid];
            if (s.offset + s.length <= i) lo = mid + 1;
            else hi = mid;
        }
        if (lo < count) {
            const auto& s = segments[lo];
            if (s.encoding == WitnessEncoding::PackedSigned && s.source_bits == bits &&
                s.offset <= i && s.source_count >= 8 && i - s.offset <= s.source_count - 8 &&
                ((i - s.offset) * bits) % 8 == 0) {
                const auto* source = static_cast<const uint8_t*>(s.source) + (i - s.offset) * bits / 8;
                for (unsigned j = 0; j < bits; ++j) out[byte + j] = source[j];
                continue;
            }
        }
        uint64_t value = 0;
        const unsigned mask = (1u << bits) - 1;
        for (unsigned j = 0; j < 8 && i < live; ++j, ++i) {
            while (lo < count && segments[lo].offset + segments[lo].length <= i) ++lo;
            if (lo < count && segments[lo].offset <= i)
                value |= uint64_t(unsigned(digit(segments[lo], i, success)) & mask) << (j * bits);
        }
        for (unsigned j = 0; j < bits && byte + j < bytes; ++j)
            out[byte + j] = uint8_t(value >> (j * 8));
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
                  s.length % stride || s.source_count != s.length / s.digit_planes ||
                  s.source_count > SIZE_MAX / sizeof(uint64_t))) ||
                (s.encoding == WitnessEncoding::NegativeBinary && s.source_count > s.length) ||
                ((s.encoding == WitnessEncoding::PackedSigned || s.encoding == WitnessEncoding::SignedDigits) &&
                 (!s.source_bits || s.source_bits > bits || s.source_count > s.length)) ||
                (!rows && s.encoding != WitnessEncoding::NegativeBinary &&
                 s.encoding != WitnessEncoding::PackedSigned && s.encoding != WitnessEncoding::SignedDigits)) {
                free_witness(plan);
                return cudaErrorInvalidValue;
            }
            Segment segment{s, {}, 0, 0};
            if (rows) {
                using U128 = unsigned __int128;
                const U128 base = U128{1} << s.source_bits;
                const U128 sum = ((U128{1} << (s.digit_planes * s.source_bits)) - 1) / (base - 1);
                segment.decomposition = commit_decomposition(s.digit_planes, s.source_bits);
                segment.positive_limit = uint64_t(std::min<U128>(UINT64_MAX, sum * (base / 2 - 1)));
                segment.negative_limit = uint64_t(std::min<U128>(UINT64_MAX, sum * (base / 2)));
            }
            plan->host.push_back(segment);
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

cudaError_t record_witness(const WitnessPlan* plan, uint8_t* packed, size_t capacity,
                           unsigned* success, cudaStream_t stream) {
    if (!plan || !packed || !success || capacity < plan->bytes) return cudaErrorInvalidValue;
    const auto destination = reinterpret_cast<uintptr_t>(packed);
    for (const auto& segment : plan->host) {
        const auto source = reinterpret_cast<uintptr_t>(segment.source);
        const size_t source_bytes = segment.encoding == WitnessEncoding::NegativeBinary
            ? (segment.source_count + 7) / 8
            : segment.encoding == WitnessEncoding::PackedSigned
                ? (segment.source_count * segment.source_bits + 7) / 8
                : segment.source_count * (segment.encoding == WitnessEncoding::SignedDigits ? 1 : sizeof(uint64_t));
        if (source_bytes && (source <= destination ? destination - source < source_bytes : source - destination < plan->bytes))
            return cudaErrorInvalidValue;
    }
    const unsigned blocks = unsigned(std::min<size_t>(max_blocks, ((plan->live + 7) / 8 + threads - 1) / threads));
    begin<<<1, 1, 0, stream>>>(success);
    pack<<<blocks, threads, 0, stream>>>(plan->segments, unsigned(plan->host.size()), plan->live,
                                        plan->bits, plan->bytes, packed, success);
    return cudaGetLastError();
}

void free_witness(WitnessPlan* plan) {
    if (!plan) return;
    if (plan->segments) cudaFree(plan->segments);
    delete plan;
}

} // namespace akita_cuda
