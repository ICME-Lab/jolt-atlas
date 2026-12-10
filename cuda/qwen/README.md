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
admitted carry order, bound instance descriptor and packed witnesses. A
three-stage B300 run with dense and one-hot sources passed the CPU chain
verifier under the same sumcheck-round Pow policy.

### PCS benchmark and CPU verification

Build the CUDA benchmark with `make -C cuda/qwen akita-bench CUDA_ARCH=sm_103`.
Use the Akita fixture tools with the same round-Pow policy as the CUDA
build. In a dedicated copy of the generated `reference/upstream`, apply
the [opening-chain patch](../../bench/akita-opening-chain/akita-opening-chain.patch)
and point the benchmark crate's `akita` path at that copy.

The `cuda-chain-fixture` binary takes a schedule catalog, case directory,
stage count, variable limit, and `export`, `verify`, or `reference`. Build it with
`--features akita-pcs/cuda-sumcheck-no-pow`. The tool selects this
transcript policy for both export and verification. Export prints the admitted
catalog row index for each stage. Use the layout exporter to write those
rows as `layout-0`, `layout-1`, and so on in the case directory. For the
standalone dense benchmark, use the pinned `fp64_dense.aks` catalog,
one stage, and 29 or 30 variables. Pass 0 to select the largest singleton
in that catalog. Export its layouts with the
`--matched-dense` flag.

Run `akita-bench CASE_DIR 3` for one warm-up and three measured samples.
It times Commit and Opening with CUDA events and samples total device
memory. The fixture verifier reads only the public commitment payloads
and the produced proof. For standalone dense cases, the input generator
reuses the prior benchmark's SplitMix indicator table in dense form.
The multi-stage case uses synthetic dense values and native one-hot indices
with a schedule from the Qwen catalog. It selects the source format from
the Qwen group order. `reference` produces and verifies the same grouped
fixture on the CPU. To reproduce the three-stage case, use
`results/qwen3-v16-schedule-sweep/schedule-1.akita` in the benchmark crate
with a stage count of 3 and a variable limit of 32.

Build the Linux executable on a Mac before renting the GPU. Run
`make -C cuda/qwen prepare-akita` locally and then build with the x86-64
CUDA development image. An NVIDIA GPU is only needed to run the result.

```sh
docker run --rm --platform linux/amd64 -v "$PWD/cuda/qwen:/qwen" \
  nvidia/cuda:13.3.0-devel-ubuntu24.04 bash -lc '
    cd /qwen
    make -j6 -C build/akita-grouped CUDA_ARCH=sm_103 build/sm_103/libakita_cuda.a
    nvcc -O3 -std=c++17 -arch=sm_103 -Ibuild/akita-grouped akita-bench.cu \
      build/akita-grouped/build/sm_103/libakita_cuda.a -o build/akita-bench-b300
  '
```
