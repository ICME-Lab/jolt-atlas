#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace akita_cuda {

// Supply fragments in the canonical Akita transcript order. With no length
// pointer, the fragment has exactly capacity bytes. The wide length is for
// WitnessBindingRecords; the narrow length is for the sumcheck records.
struct OpeningFragment {
    const uint8_t* bytes;
    size_t capacity;
    const unsigned* length{};
    const size_t* wide_length{};
    const unsigned* success{};
};

struct OpeningWireRecords {
    size_t size;
    unsigned success;
};

struct OpeningWirePlan;
cudaError_t prepare_opening_wire(OpeningWirePlan** plan, const OpeningFragment* fragments, unsigned count,
                                 cudaStream_t stream);
size_t opening_wire_capacity(const OpeningWirePlan* plan);
cudaError_t record_opening_wire(const OpeningWirePlan* plan, uint8_t* proof, size_t capacity,
                                OpeningWireRecords* output, cudaStream_t stream);
void free_opening_wire(OpeningWirePlan* plan);

} // namespace akita_cuda
