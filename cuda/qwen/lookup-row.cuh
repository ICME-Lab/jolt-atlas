#pragma once

#include "lookup.cuh"

namespace qwen_cuda {

struct LookupRowInput {
    const uint8_t* keys;
    const Ext* address_point;
    const Ext* row_anchor;
    const Ext* table_value;
    // Claim after the address sumcheck, before the row reduction.
    const Ext* claim;
    akita_cuda::Duplex* transcript;
    size_t live;
    unsigned row_variables, chunks;
};

struct LookupRowOutput {
    uint8_t* proof;
    Ext* point;
    Ext* lane_tables; // 16 per chunk, shared with selector grouping
    Ext* values;      // each selector opening after removing zero-key padding
    unsigned* valid;
};

size_t lookup_row_workspace_bytes(unsigned variables, unsigned chunks);
size_t lookup_row_proof_bytes(unsigned variables, unsigned chunks);
cudaError_t record_lookup_rows(LookupRowInput input, LookupRowOutput output,
                               void* workspace, size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
