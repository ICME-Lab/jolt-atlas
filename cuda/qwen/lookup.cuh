#pragma once
#include "product.cuh"

namespace qwen_cuda {

struct LookupInput {
    const uint8_t* digit[5]; // each device column is one native Shout lane
    const int32_t* table;
    const Ext *anchor, *claim, *gamma, *range_tag;
    size_t live;
    unsigned entries, chunks, row_variables;
    akita_cuda::Duplex* transcript;
    bool quotient_lookup{};
};

struct LookupOutput {
    uint8_t* proof; // address rounds, row rounds, then row terminal values
    Ext *address_point, *row_point, *lanes, *value;
    unsigned* valid;
};

// The claim and optional numeric mixing challenge have already been bound
// by the calling v16 relation. A null gamma denotes a value-only lookup.
// The terminal openings in value are adjusted to the live rows.
size_t lookup_workspace_bytes(LookupInput input);
size_t lookup_proof_bytes(LookupInput input);
cudaError_t record_lookup(LookupInput input, LookupOutput output, void* workspace,
                          size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
