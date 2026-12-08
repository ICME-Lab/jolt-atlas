# Akita fp64 CUDA opening

This directory implements the opening prover in CUDA over
`Ext2<Prime64Offset59>`. The native library does not link Akita's Rust prover.
The protocol baseline is Akita revision
`b2a2506e0f3b4f86321106d253c4a8521c434e99` with the
[round-PoW policy](upstream-sumcheck-no-pow.patch). The policy disables
sumcheck-round PoW and retains scheduled work between sumchecks.

## Stage 1

[opening.cuh](opening.cuh) exposes the Stage 1 proof plan. It starts at the
output of ring switching. The caller supplies the resident packed witness,
the equality point in physical-address order, the Keccak checkpoint and the
admitted schedule. The schedule includes any interstage PoW difficulties and
the direct physical-L2 response geometry. No proof-dependent CPU weights or
challenges are inputs.

The CUDA graph runs the range product substages, their batching challenges,
the optional direct physical-L2 response and fused sumcheck, and the range
evaluation. It shares the product and leaf scratch buffers. It keeps proof
records, the encoded Stage 1 bytes, and the continuing transcript on the
GPU. A graph can be replayed with a different device input slot of the same
geometry. The scalar norm cap check stays in the graph.

The Stage 2 CUDA sumcheck in [sumcheck.cuh](sumcheck.cuh) remains a separate
primitive with factored relation and trace weights, sparse compression
terms and a compact quotient prefix. This checkout does not yet provide
the Stage 2 boundary preparation, extension-opening reduction, ring-switch
prover, Stage 3 or recursive suffix for a complete opening.

## Build and check

```sh
make CUDA_ARCH=sm_103
make host-check
build/sm_103/sumcheck-check
```

The B300 executable requires a CUDA device to run. Its standalone Stage 1
check reads the emitted proof bytes and compares their round polynomials,
nonce search, final claims and checkpoint against scalar computations. The
fixtures exercise bases 4, 8, 16, 32 and 64, with and without direct L2. The
test rebinds the device source and replays the same graph. The remaining
CUDA tests cover the individual Stage 1 and Stage 2 kernels.
