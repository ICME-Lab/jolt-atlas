#pragma once
#include "product.cuh"

namespace qwen_cuda {

struct AttentionClaim {
    const uint8_t* exponent_digit[5]; // a single head, causal rank order
    const int32_t* exponent;
    const int32_t* value; // token-major, pointer starts at this head's KV channels
    unsigned entries, chunks, tokens, width, value_stride;
    const Ext* anchor; // channel coordinates, then token coordinates
    akita_cuda::Duplex* transcript;
    bool quotient_lookup{};
    AttentionWindow window{};
};

struct AttentionClaimOutput {
    uint8_t* proof; // two starting claims, a key-axis sumcheck, two terminal factors
    Ext* key_point;
    Ext* numerator; // initial weighted numerator, consumed by the quotient relation
    Ext* exponent_value;
    Ext* value_value;
    Ext* denominator_value; // evaluation of Z - 1
    unsigned* valid;
};

size_t attention_claim_workspace_bytes(AttentionClaim input);
cudaError_t record_attention_claim(AttentionClaim input, AttentionClaimOutput output,
                                  void* workspace, size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
