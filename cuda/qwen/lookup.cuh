#pragma once

#include "product.cuh"

namespace qwen_cuda {

struct LookupAddressInput {
    const uint8_t* keys; // live rows, with one contiguous span per nibble
    const int32_t* table;
    const Ext* low_weights;
    const Ext* high_weights;
    const Ext* padding;
    const Ext* output;
    const Ext* address;
    const Ext* gamma; // zero for the packed exponent lookup
    const Ext* tag;
    akita_cuda::Duplex* transcript;
    size_t live, low_count;
    unsigned table_entries, chunks;
};

struct LookupAddressOutput {
    uint8_t* proof; // chunks * 4 rounds, 32 bytes each
    Ext* point;
    Ext* table_value;
    Ext* claim;
    unsigned* valid;
};

struct LookupAddressPlan;

cudaError_t prepare_lookup_address(LookupAddressPlan** out, LookupAddressInput input,
                                   LookupAddressOutput output, void* workspace, size_t bytes);
size_t lookup_address_workspace_bytes(unsigned chunks);
cudaError_t record_lookup_address(const LookupAddressPlan* plan, cudaStream_t stream);
void free_lookup_address(LookupAddressPlan* plan);

} // namespace qwen_cuda
