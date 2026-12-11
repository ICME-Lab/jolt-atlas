#pragma once

#include "selector.cuh"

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
};

struct ProductTerm {
    const Ext* coefficient; // null is one
    unsigned left, right;
};

struct ProductInput {
    const ProductColumn* columns; // device, canonical proof order
    const ProductTerm* terms;     // device
    unsigned column_count, term_count, variables, unweighted;
    const Ext *anchor, *claim;
    akita_cuda::Duplex* transcript;
};

struct ProductOutput {
    uint8_t* proof; // compressed rounds, then the terminal columns
    Ext *point, *terminal;
    unsigned* valid;
    Ext* final_claim{};
    bool omit_terminal{};
};

size_t product_workspace_bytes(ProductInput input);
cudaError_t record_product(ProductInput input, ProductOutput output, void* workspace,
                           size_t bytes, cudaStream_t stream);

} // namespace qwen_cuda
