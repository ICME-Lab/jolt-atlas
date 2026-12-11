#pragma once

#include "selector.cuh"
#include "sequence.cuh"
#include "attention-window.cuh"

namespace qwen_cuda {

struct ProductDigits {
    const uint8_t* digit[16];
    unsigned stride[16]; // zero denotes unit stride
    unsigned count;
    uint64_t bias;
    unsigned entries;
    const int32_t* table; // optional public LUT, indexed by the decoded unsigned key
};

struct ProductColumn {
    const uint64_t* base;
    const Ext* extension;
    size_t live;
    const uint8_t* digit{};
    const int32_t* signed_word{};
    const int64_t* score{};
    const uint32_t* indices{}; // UINT32_MAX selects zero
    size_t stride{1};
    Ext constant{}; // used when no source pointer is present
    const ProductDigits* packed{};
    unsigned width{}, pitch{}, row_stride{}; // optional rectangular view, row_stride=0 broadcasts columns
    bool broadcast{};
    bool causal{}; // packed triangular rows, zero above the diagonal
    const SequenceBlock* sequence{}; // compact public values or source cells
    bool sequence_public{};
    size_t start{};
    size_t causal_pairs{}; // select a head's packed digits or maximum
    unsigned head_rows{}; // nonzero for the maximum source
    AttentionWindow window{};
    const AttentionWindow* windows{};
    unsigned window_heads{};
};

struct ProductTerm {
    const Ext* coefficient; // null is one
    unsigned left, right;
    unsigned equation{};
    unsigned third{UINT32_MAX};
};

struct ProductInput {
    const ProductColumn* columns; // device, canonical proof order
    const ProductTerm* terms;     // device
    unsigned column_count, term_count, variables, unweighted;
    const Ext *anchor, *claim;
    akita_cuda::Duplex* transcript;
    const Ext* mixing{}; // optional independent coefficients for public equations
    bool cubic{};
};

struct ProductOutput {
    uint8_t* proof; // compressed rounds, then the terminal columns
    Ext *point, *terminal;
    unsigned* valid;
    Ext* final_claim{};
    bool omit_terminal{};
};

size_t product_workspace_bytes(ProductInput input);
// The caller guarantees zero operands beyond 2^active_variables.
size_t product_workspace_bytes(ProductInput input, unsigned active_variables);
cudaError_t record_product(ProductInput input, ProductOutput output, void* workspace,
                           size_t bytes, cudaStream_t stream);
cudaError_t record_product(ProductInput input, ProductOutput output, void* workspace,
                           size_t bytes, cudaStream_t stream, unsigned active_variables);

} // namespace qwen_cuda
