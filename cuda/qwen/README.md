# Native Qwen3 CUDA prover

The design is in [Qwen3 CUDA prover](../../specs/qwen3-cuda-prover.md).
This directory uses the CUDA Akita field, transcript and proof kernels from
commit `a9bb9475acbe2c07cc0f63c68981f02d82608ee3`. The grouped build applies
the local patches to a generated checkout in `build/akita-grouped`.

## CUDA layer components

- `forward.cu` records a Q10 block forward pass. The projection weights are
  packed once. Attention uses causal query tiles, exact limb GEMMs and v16
  rounding. The caller supplies native selector destinations and live tensor
  views. Scores can optionally stay resident for later reductions.
- `product.cu` records compressed product rounds over fp64 Ext2, with split
  equality weights, fold-and-reduce kernels, and a resident tail. It reads
  compact base and integer sources directly.
- `lookup.cu` reduces the public-table read over the address and row axes.
  `selector.cu` aggregates the native 16-way lanes, proves the lane and row
  relations, and hands the result to Akita. The row equality column is kept
  factored. `attention-proof.cu` reduces a head's weighted-value contraction
  from native exponent addresses and the V tensor. `scores.cu` reduces
  separable causal-score claims with the canonical dyadic tile order.
- `pcs.cu` prepares grouped Akita commitments with a shared NTT workspace.
  Resident commitment images are retained for opening. `layer.cu` captures
  the forward, commitment, and model proof steps in order and submits Akita's
  graph on the same stream. The layer arena can be shared across forward,
  commitment and model reductions, which execute in sequence.

- `projection-proof.cu`, `maximum.cu` and `relations.cu` record the grouped
  projections, sparse causal maximum, attention division, shifted exponent
  relation and SiLU. `claims.cu` batches evaluations, routes their weights,
  and reduces signed projection outputs to their digit evaluations.
- The standalone path in `layer.cu` initializes the Akita transcript from
  the model reduction bytes and assembles the proof envelope on the device.

## Prove up to five linked layers

Use a checkpoint stream exported by `bench/qwen3_segment_input.py --layers 5`
and a matching multi-row Akita catalog. For 128 tokens, use
`bench/akita-opening-chain/results/qwen3-v16-schedule-sweep/schedule-128.akita`.
Build the CUDA prover and Rust tool with the same Akita policy as for one layer.

```sh
export AKITA_CUDA_OPENING=1
qwen3-layer --cuda-chain-export "$CATALOG" "$CHECKPOINT_INPUT" "$CASE" 5
for i in 0 1 2 3 4; do
  python3 cuda/qwen/build/akita-grouped/export-commitment.py /tmp \
    --grouped-catalog "$CATALOG" --grouped-row "$(cat "$CASE/$i/row")" \
    --write-opening-layout "$CASE/$i/layout"
done
cuda/qwen/build/sm_103/qwen-prove --chain "$CHECKPOINT_INPUT" "$CASE" 5
qwen3-layer --cuda-chain-verify "$CATALOG" "$CHECKPOINT_INPUT" "$CASE" 5
```

The first four layers each contribute one Akita fold. The fifth closes the
chain. The next layer uses the previous output hidden state and commitment on
the GPU. Per-layer `reductions`, `opening`, and `payload` files carry the
proof and statement. The verifier reads public layout headers, verifies
the compact reductions and recomputes the initial hidden state and every
layer's weight commitment from the trusted checkpoint stream. It compares
the consecutive hidden commitments and verifies the Akita chain. The following
layer reuses the verified signed range of the carried hidden state when it
fits the next input range. RMSNorm applies one rounding after both
multiplications. Re-export model artifacts after updating the prover.
The existing 128-token chain catalog still accepts the smaller selector
layouts.

Select `QWEN_GPU_PROFILE_OPENING=1` for fold timings on every layer.
To compare selector scheduling, run the same five-layer case twice with
the same binary, once with `QWEN_GPU_COMMIT_AFTER_FORWARD=1` and once with
that variable unset. Use the same checkpoint and schedule in both runs.

The default chain runs each layer to completion before preparing the next.
For an opening overlap comparison, run the same case with
`QWEN_GPU_CHAIN_SCHEDULE=serial` and `QWEN_GPU_CHAIN_SCHEDULE=overlap`.
Both modes prepare and retain all layer buffers before launching. The overlap
mode uses separate CUDA streams for model proving and Akita opening. A layer
can start model proving after the previous layer's model graph finishes.
Its opening waits for its own model claims and the preceding fold.

Compare `critical_device_ms` for the GPU chain and `elapsed_ms` for the full
command, including planning, weight setup and output writes. For preplanned
modes, `pipeline_layer` reports model and opening intervals relative to the
start of the first model graph. The per-layer device intervals can overlap.

## Prove one layer

Build the native prover and a Rust verifier with the CUDA Akita sumcheck
policy. The public exporter uses the checkpoint's public layout and a
selected schedule. It does not generate a reference trace or a CPU proof.

```sh
make -C cuda/qwen prepare-akita
make -C cuda/qwen prove CUDA_ARCH=sm_103

# Run the Rust tool built with --features akita-pcs/cuda-sumcheck-no-pow.
# For the three-token fixture, row 3 of qwen3-v15-schedule-3.akita is the root.
export AKITA_CUDA_OPENING=1
qwen3-layer --cuda-public "$CATALOG" "$ROW" "$CHECKPOINT_INPUT" "$CASE"
python3 cuda/qwen/build/akita-grouped/export-commitment.py /tmp \
  --grouped-catalog "$CASE/catalog.akita" --grouped-row 0 \
  --write-opening-layout "$CASE/layout"
cuda/qwen/build/sm_103/qwen-prove "$CHECKPOINT_INPUT" "$CASE" "$CASE/layout"
qwen3-layer --cuda-statement "$CASE/catalog.akita" 0 "$CHECKPOINT_INPUT" \
  "$CASE/statement" "$CASE/payload"
qwen3-layer "$CASE/statement" --verify "$CASE/proof"
```

The CUDA program commits the weights once during model setup. Each proof
computes the layer, writes the native Shout keys, commits the input and
output hidden states and the selector shards, and records the complete
model reduction and Akita opening. The host reads the finished proof and
public commitments. The verifier reconstructs the public statement from
those commitments and the selected catalog. Use `QWEN_GPU_DIAGNOSTICS=1`
to capture device validity at each model reduction boundary.
The layer uses a rounded reciprocal per RMSNorm row and a 16-bit
shift per element. Regenerate selector and public program files with the
matching Rust exporter. The selector file format is `QW16DIG3`.

To benchmark the compact Qwen3 profile, export the input with
`bench/qwen3_segment_input.py --compact-nonlinear --gated-bounds bench/runs/qwen3-gated-output-search-bounds.json`
and regenerate the public export. This keeps Q10 model tensors and uses
Q14 RMSNorm reciprocals, Q4 RoPE and gate values, and Q7 exponent weights
capped at 127. Add `--separate-exponent-address` for a same-precision run
without quotient reuse. Set `QWEN_GPU_TWO_LIMB_EXPONENT=1` for a
same-proof comparison against two weight limbs.
`components-check attention-weights` compares both CUDA paths at several
lengths, checks byte-for-byte output agreement, and reports GPU time and
scratch bytes. Select a catalog row that covers all profiles in a paired run.

For an isolated MLP comparison, add `--mlp-q8` to the compact export. It
keeps the integer up dot, rounds the SiLU product to Q8, and uses an
eight-bit shift after the down projection. This export requires the
checkpoint-specific gated bounds file. Export its public proof case again
against the same catalog row. Both profiles still use dense causal
Attention. Set `QWEN_GPU_PROFILE_DOWN=1` on both runs to measure the down
projection within the forward graph.

Set `QWEN_GPU_PROFILE_SHOUT=1` to time the address and row rounds for each
Shout shard. The first three row rounds evaluate from compact keys and
small challenge-weighted tables. After the first two row challenges,
the third round writes the first folded pair array. The remaining Shout
time includes coefficient routing, transcript draws, and the batch checks. The runner reports GPU timestamps by proof phase, device memory usage at allocation
boundaries, and the sampled execution peak. The shared workspace is
reported once, with its requirement for each phase. Set
`QWEN_GPU_PROFILE_OPENING=1` for per-level Akita timestamps in addition
to the end-to-end phase timings. Use the default run for latency comparisons.
Dense claim reduction sizes its fold buffers to the live operands and keeps
the full commitment domain and transcript round count. See the
[v16 B300 baseline](../../bench/runs/qwen3-cuda-b300-proof.csv) and the
[QW17 B300 comparison](../../bench/runs/qwen3-cuda-b300-live-proof.csv).
The QW17 comparison uses three interleaved runs per variant and one
additional Akita-profiled run. Use row 2 of the 128-token schedule sweep
catalog for the 128-token layer-zero fixture.

Standalone proofs use the QW18PROF format. The verifier also accepts saved
QW17PROF and QW16PROF proofs. Regenerate CUDA public exports for QW18PROF
because the batched reductions use a new transcript domain. During public export, SHA3-256
hashes the canonical public program frames with commitment slots zeroed.
The GPU transcript absorbs that digest and the ordered commitment digests.
The Rust verifier recomputes the program digest from the public statement.
The three-token fixture absorbs 176 bytes instead of 122.20 MiB.

## Reusing the model setup

Append one or more `HIDDEN_INPUT OUTPUT_DIR` pairs to `qwen-prove` to prove
additional inputs with the same model and public case in one process:

```sh
mkdir -p "$OUTPUT_DIR"
cuda/qwen/build/sm_103/qwen-prove "$CHECKPOINT_INPUT" "$CASE" "$CASE/layout" \
  "$HIDDEN_INPUT" "$OUTPUT_DIR"
qwen3-layer --cuda-statement "$CASE/catalog.akita" 0 "$CHECKPOINT_INPUT" \
  "$OUTPUT_DIR/statement" "$OUTPUT_DIR/payload" "$REGISTERED_WEIGHTS"
qwen3-layer "$OUTPUT_DIR/statement" --verify "$OUTPUT_DIR/proof"
```

`HIDDEN_INPUT` contains exactly one input hidden tensor as little-endian
signed 64-bit integers in checkpoint order. The checkpoint supplies the
first input. Every subsequent request uses the same tensor shape, weights,
Akita profiles, and public program. The model's commitment and its opening
material stay on the GPU. The GPU timing line `setup_ms weight_commit` is
separate from each request's `gpu_ms`.

The setup writes the weight commitment as `$CASE/model-weight.commitment`.
Use a copy registered by trusted model setup as `REGISTERED_WEIGHTS` when
creating the verifier statement. The verifier statement builder checks the
request's weight commitment against that copy. Existing standalone artifacts
and verification commands keep their original format.

## Component checks

```sh
make -C cuda/qwen all components-check CUDA_ARCH=sm_103
qwen3-layer --cuda-trace-oracle /tmp/qwen-trace-oracle < /tmp/qwen-checkpoint-input
cuda/qwen/build/sm_103/components-check /tmp/qwen-trace-oracle
```

The last command requires an NVIDIA GPU. With no oracle argument, it
checks compressed product rounds, a padded lookup, a native selector
shard, signed projection digits, and a sparse causal maximum reduction.
These component timings are single CUDA event intervals on synthetic inputs.
To time only the forward pass, append `forward` to the command with the
oracle. The harness checks the output against the CPU oracle and reports
21-run medians for direct launch, graph replay, and separately timed direct
execution sections. The forward numbers start after weight upload and
packing. With an oracle it also checks the Qwen block's final hidden state
against the CPU fixture.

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
retain their respective GPU paths. The Akita source API also accepts
256-way indices. Every byte in the live range is a valid index in that mode.
Pass the logical coefficient count separately so padded rows remain zero.
The Qwen Shout kernel still uses 16-way indices. The `byte-onehot`
component check compares the 256-way CUDA commitment, packing, and fold
response against the corresponding dense input, including index 255 and
a chunk that spans two rings. The root absorbs the ordered commitment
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
memory. It reports the shared commitment input and product workspace
and releases that workspace before opening. The fixture verifier reads only the public commitment payloads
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

## Standalone Akita digit-width comparison

The fixture encodes the same synthetic 16-bit values with either 4-bit or
8-bit one-hot digits. Generate the case and its layout with the prepared
Akita exporter.

```sh
python3 cuda/qwen/build/akita-grouped/export-commitment.py /tmp \
  --range-width 4 --log-values 14 --write-opening-case /tmp/width4.case
```

Pass `/tmp/width4.layout` and `/tmp/width4.case` to
`commitment-check --onehot-opening` followed by the output proof path.
Run the exporter with the same width and value count and
`--verify-opening <proof>` to verify the result.
