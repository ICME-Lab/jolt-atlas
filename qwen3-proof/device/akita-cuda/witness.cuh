#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace akita_cuda {

enum class WitnessEncoding : unsigned { CanonicalRows, CenteredRows, NegativeBinary, PackedSigned, SignedDigits };

// Physical intervals from Akita's WitnessLayout. Gaps are zero. Canonical
// and centered rows store contiguous u64 field residues and i64 fold
// responses, respectively. They emit [row][digit][coefficient].
// For packed sources, source_count counts live digits before zero padding.
struct WitnessSegment {
    size_t offset, length;
    const void* source;
    size_t source_count;
    WitnessEncoding encoding;
    unsigned row_width{}, digit_planes{}, source_bits{};
};

struct WitnessPlan;
cudaError_t prepare_witness(WitnessPlan** plan, const WitnessSegment* segments, unsigned count,
                            size_t live_digits, unsigned digit_bits, cudaStream_t stream);
size_t witness_bytes(const WitnessPlan* plan);
size_t witness_digits(const WitnessPlan* plan);
unsigned witness_digit_bits(const WitnessPlan* plan);
// success is set to zero if a coefficient does not fit its scheduled planes.
cudaError_t record_witness(const WitnessPlan* plan, uint8_t* packed, size_t capacity,
                           unsigned* success, cudaStream_t stream);
void free_witness(WitnessPlan* plan);

} // namespace akita_cuda
