# Native Qwen3 CUDA prover components

The design is in [Qwen3 CUDA prover](../../specs/qwen3-cuda-prover.md).
This directory uses the CUDA Akita field, transcript and proof kernels from
commit `a9bb9475acbe2c07cc0f63c68981f02d82608ee3`. The grouped build applies
its patch to a generated copy in `build/akita-grouped`.

The product kernel takes a factored equality and emits the compressed v16
round evaluations. It can write the proof message, absorb its canonical
words, sample the challenge and update the claim within the finishing
kernel. A caller supplies the already bound transcript state. Base-field
columns become extension columns when folded. Folding uses separate input
and output storage so that CUDA blocks can read the old round independently.

The Shout kernel emits a 16-bin weighted histogram from one native index
per row. The caller issues it for each independent coefficient span used by
the lane relation. It ignores 255 as the native padding sentinel and marks
other invalid keys in a device flag that the caller initializes to zero.

```sh
make -C cuda/qwen host-check AKITA_DIR=/path/to/cuda/akita
make -C cuda/qwen device-check CUDA_ARCH=sm_103 AKITA_DIR=/path/to/cuda/akita
cuda/qwen/build/sm_103/round-device-check
```

The host check tests the arithmetic independently of CUDA. The device check
compares round samples, graph replay of column folding, and the sparse Shout
histograms with direct calculation. The full model prover and witness producer still need to call these components.

## Grouped Akita opening

```sh
make -C cuda/qwen prepare-akita
make -C cuda/qwen grouped-akita CUDA_ARCH=sm_120
```

The second command builds `libakita_cuda.a` for an RTX 5090. Use `sm_103`
for B300. An existing repository clone must contain the pinned commit.
Fetch the wip branch if the pinned commit is missing locally.

Export an admitted schedule row using the generated Akita tools. The row
index is the index in the catalog's canonical order.

```sh
python3 cuda/qwen/build/akita-grouped/export-commitment.py /tmp \
  --grouped-catalog bench/akita-opening-chain/results/qwen3-v16-schedule-1024.akita \
  --grouped-row 0 --write-opening-layout /tmp/qwen-grouped.layout
```

Prepare each committed source with the matching group of that layout. Each
source supplies its device commitment view, point, evaluation, and canonical
commitment digest prefix. Dense coefficients and native 16-way indices
retain their respective GPU paths. The root absorbs the ordered commitment
digests, points, and evaluations after the canonical instance preamble.

For an intermediate stage, use the admitted carry schedule and set
`carry_only`. Supply the root descriptor with the canonical `/carried-root`
suffix and the digest prefix for the successor. Launch the resulting graph
on the preparation stream. `opening_carry` exposes the packed witness,
commitment material, point, evaluation and transcript as device views for
the next root. If the producer graph is discarded after replay, transfer
the resident state with `take_opening_carry` and retain it through the next
stage's replay. Supply the final layout with `carry_only` cleared to run the
remaining recursion and terminal proof. `prepare_opening_chain_wire`
sets up device-side assembly of the ordered stage proof bytes.

This path targets the Qwen catalogs with one evaluation per commitment group
and direct setup evaluation across carry edges. The caller supplies the
admitted carry order, bound instance descriptor and packed witnesses. The
device path for the complete chain still needs a proof replay against the
CPU chain verifier.
