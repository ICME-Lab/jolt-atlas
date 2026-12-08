# Akita fp64 CUDA sumcheck

This implements the Stage 2 raw relation with dense, already prepared linear weights, over Akita's `Ext2<Prime64Offset59>`. The sumcheck starts with the claim for

```text
sum_x gamma * eq(r1, x) * w(x) * (w(x) + 1) + w(x) * linear_weight(x)
```

The flat witness uses Akita's packed signed-digit encoding. The caller supplies its physical order, the padded linear weights, and the equality point in the same variable order. The input transcript is the word-aligned Spongefish 0.8 Keccak duplex just before the public Stage 2 claim is absorbed. Output includes the compressed records, sampled point, final claim, witness evaluation, and the transcript state before the enclosing protocol absorbs that evaluation. `success` covers challenge decoding and the final algebraic claim check.

The graph reads packed digits directly. Large rounds fuse folding with the next polynomial's partial sums. The two parts of the equality weight are kept in separate tables and the outer factor is applied after block reduction. Two reusable buffers hold the folded prefixes. The final block handles the small rounds and the device transcript. Stage 2 round grinding is omitted.

Build with `make CUDA_ARCH=sm_103`. On a CUDA machine, `build/sm_103/stage2-check` compares the graph's rounds at four points against a direct CPU sum, checks all challenges against a scalar duplex, and covers the transition to the final block and graph replay. `make host-check` checks the field arithmetic and round identities on the host.

The API takes a prepared dense weight table and duplex state. Akita opening integration, Stage 1, the factored-weight path, and optional compressed-payload and norm relations remain outside this implementation. A full opening needs those paths and a prover/verifier grinding plan that agrees on the omitted round work.
