#pragma once

#include "round.cuh"

namespace qwen_cuda {

struct ProductShape {
    unsigned variables, unweighted;
    unsigned columns, terms;
};

struct ProductInput {
    // The descriptors are host metadata; their arrays and other pointers
    // refer to device allocations. Terms are uploaded once per relation.
    const Column* columns;
    const Term* terms;
    const Ext* equality;
    const Ext* claim;
    akita_cuda::Duplex* transcript;
};

struct ProductOutput {
    uint8_t* proof;
    Ext* point;
    Ext* terminal;
    Ext* claim;
    unsigned* valid;
    bool bind_terminal = true;
};

struct ProductPlan;

size_t product_workspace_bytes(ProductShape shape, const Column* columns);
size_t product_proof_bytes(ProductShape shape);
cudaError_t prepare_product(ProductPlan** out, ProductShape shape, ProductInput input,
                            ProductOutput output, void* workspace, size_t workspace_bytes);
cudaError_t record_product(const ProductPlan* plan, cudaStream_t stream);
void free_product(ProductPlan* plan);

} // namespace qwen_cuda
