# Akita fp64 CUDA sumcheck

The optional CUDA path accelerates the Stage 1 and Stage 2 sumchecks of the
clear `fp64::Dense` opening over `Ext2<Prime64Offset59>`. It uses the selected
Akita schedule and retains proof of work at sites outside sumcheck rounds.
The same packed witness allocation serves both stages of each fold.
The device draws the round challenges inside the CUDA graphs. The host reads
back the completed rounds in one transfer and appends them through Akita's
standard proof channel. It checks the challenges and final Keccak checkpoint
before the opening continues. Akita's ordinary verifier reads the resulting
argument under the same no-round-Pow configuration.

`cuda-opening` makes the backend available. `AKITA_CUDA_OPENING=1` selects
both the backend and the corresponding proof policy for `fp64::Dense`.
Set it for the prover and verifier when exchanging CUDA proofs. Leaving it
unset selects the canonical CPU grinding plan. A verifier-only build can
enable `cuda-sumcheck-no-pow` and set the same flag without linking CUDA.

Stage 1 keeps the existing direct basis-4 and basis-8 path. Larger bases use the
canonical product substages and their batched leaf. The kernels aggregate
ordered class pairs before evaluating them, use the small quartet histogram
where Akita does, and only materialize folded rows after the first two rounds.
The direct physical-norm route merges the response square sum into the leaf
sumcheck using the scheduled challenge. This is the route selected by the
catalog rows for `2^20` and `2^29` entries. The integer norm claim and its
response inputs use Akita's existing host preparation.

Stage 2 folds quotient relation factors independently, processes compression
terms only on their support, and keeps opening-trace sources separate from
physical-lane weights. It folds source coefficients before collapsing the
linear trace to one weight per lane. The same trace representation carries the
response-norm weights. The graph does not expand these trace sources over the
full coefficient domain. For factored inputs with up to three bits per digit
and at least three coefficient rounds outside the tail, the CUDA graph uses
Akita's compact quotient prefix. One packed scan builds quad classes, range
histograms, and coefficient moments for the quotient and trace terms. The
first three rounds use the histograms. Later prefix rounds use scaled quad
lookups and reuse the coefficient moments until materialization or the
single-block tail. Folded buffers only cover live entries and allocate
linear-weight storage only for the dense component.

The bridge batches the transcript, equality point, and other small controls
into one transfer per sumcheck. It reuses instantiated graphs for matching
shapes and compression support identities. The Rust bridge hashes the
ordered compression indices as it emits them. Native callers that omit the
identity for sparse input build an uncached graph. Cached graphs are bounded
by size and count. Different shapes can reuse the scratch allocation pool.

Commitment, setup, recursive ring operations, the extension-opening
reduction, and Stage 3 use Akita's host implementation. The supported CUDA
physical-norm route is the direct square sum. The limb-Gram route is outside
this path.

## Build and verify

These patches target revision `b2a2506e0f3b4f86321106d253c4a8521c434e99` of
Akita and version 0.8.0 of Spongefish. Build the native library on Linux with
`make CUDA_ARCH=sm_103` for B300. The generated `build/sm_103/sumcheck-check`
compares native device rounds with direct host sums. `make host-check` tests
field arithmetic without a CUDA device.

Apply these patches in the Akita checkout in order.

1. `upstream-sumcheck-no-pow.patch`
2. `upstream-keccak-checkpoint.patch`
3. `upstream-sumcheck-records.patch`
4. `upstream-cuda-opening.patch`

Apply `upstream-spongefish-checkpoint.patch` in a local copy of Spongefish 0.8.0
and set `patch.crates-io.spongefish.path` to that directory. With the paths
set to the local build and Spongefish copy, run the following from Akita's
checkout. `CUDA_HOME` defaults to `/usr/local/cuda`.

```sh
AKITA_CUDA_OPENING=1 AKITA_CUDA_LIB_DIR=/path/to/akita-cuda/build/sm_103 \
  cargo --config 'patch.crates-io.spongefish.path="/path/to/spongefish-0.8.0"' \
  test --release -p akita-pcs --features cuda-opening --test cuda_dense \
  -- --ignored --exact fp64_dense
```

The test independently evaluates the dense polynomial at a quadratic-extension
point, produces the opening, and verifies it through the native Akita verifier.
The proof generator requires the CUDA path when selected and reports a device
or replay error if it cannot produce the requested stages.
