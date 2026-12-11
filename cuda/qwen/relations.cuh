#pragma once

#include "attention-proof.cuh"
#include "lookup.cuh"

namespace qwen_cuda {

struct RelationResult {
    uint8_t* proof;
    Ext *point, *terminal;
    unsigned* valid;
};

// Row-major live matrices. Quotient/range columns may read the native
// digits directly. The denominator source holds Z - 1, one value per token.
struct AttentionDivision {
    const ProductColumn* witness; // Z-1, quotient, remainder, slack
    unsigned tokens, width;
    const Ext *anchor, *numerator;
    akita_cuda::Duplex* transcript;
};

size_t attention_division_workspace_bytes(AttentionDivision in);
cudaError_t record_attention_division(AttentionDivision in, RelationResult out,
                                      void* workspace, size_t bytes, cudaStream_t stream);

struct SiluRelation {
    const ProductColumn* witness; // gate, multiplier, magnitude, remainder, quotient, optional activation
    LookupInput lookup;
    bool check_activation;
    unsigned product_shift{};
};

struct SiluResult {
    RelationResult relation;
    LookupOutput lookup;
};

size_t silu_relation_workspace_bytes(SiluRelation in);
cudaError_t record_silu_relation(SiluRelation in, SiluResult out,
                                 void* workspace, size_t bytes, cudaStream_t stream);

// One canonical power-of-two block of the exponent relation. Columns
// are maximum, score, address, then the low and high digit groups.
struct ExponentRelation {
    const ProductColumn* witness;
    unsigned variables, shift, high_bits, sentinel;
    akita_cuda::Duplex* transcript;
};

size_t exponent_relation_workspace_bytes(ExponentRelation in);
cudaError_t record_exponent_relation(ExponentRelation in, RelationResult out,
                                     void* workspace, size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
