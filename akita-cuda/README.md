# Akita fp64 CUDA opening

This directory implements CUDA opening components over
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

## Stage 1 through Stage 2

[fold_prefix.cuh](fold_prefix.cuh) builds one executable graph for both
stages. The device reads the Stage 1 checkpoint, draws the scheduled L2,
compression and relation batching challenges, and writes the Stage 2
sumcheck and final witness evaluation. Both proof fragments and the
continuing transcript stay on the device. The caller supplies the resident
ordinary relation and opening weights and their claims. Sparse support
indices are public plan data. The graph evaluates their binary weights at
the Stage 1 point.

The aligned L2 path keeps the virtual response weights factored into one
coefficient row and one lane vector. Compatible inputs still use the compact
quotient prefix. If the physical response map does not align with the
coefficient blocks, a GPU linear addend preserves the same weight at each
witness address. Its larger temporary buffer is limited to the live extent
of the input weights and mapped response.

## Stage 3

For a fold with a recursive setup contribution, the same graph can run the
ordinary Stage 3 after Stage 2. The caller provides the committed setup matrix
prefix in the base field, its coefficient weights, a device-resident
ring-side row projection recipe and the public setup slot ID. Stage 3 uses
the Stage 2 point to evaluate the recipe on the GPU and emits the degree-two
sumcheck and the setup opening evaluation. The opening point, proof bytes
and continuing transcript stay on the device. The graph contracts the base
matrix in two passes, along the row axis first and the coefficient axis
second, so it does not allocate a full extension-field matrix.

The graph supports an ordinary single setup contribution. The upstream
protocol also has an inherited setup-claim batch path, which uses a different
transcript and is not part of this graph. Ring-switch and relation input
production, extension-opening reduction and the recursive suffix are
outside the current graph.

## Dense fp64 commitment

[commitment.cuh](commitment.cuh) exposes a device-resident singleton commitment
for the same Akita revision. Populate `CommitmentSchedule` from the selected
Akita plan, with canonical device matrix prefixes in row/column/coefficient
order, the exact B slice ranges, and each compression map. Use the profile's
input width including digit columns and its physical B width. Matrix
preparation transforms these public prefixes once.

The source is either a canonical fp64 coefficient array or a packed signed
witness. The recursive mode also supports the canonical Ext2 tensor packing.
Input digitization and negacyclic NTT loads are fused. Short transforms are
batched four to a block. Frequency-domain matrix products reuse public
coefficients across pairs of input blocks and reduce bounded integer dot
products before inverse NTT and centered CRT. The paths use Akita's three
30-bit auxiliary primes, adding 12289 when the signed accumulation bound
requires it. Cyclic transforms are used by compression maps that retain a
quotient.

`record_commitment` enqueues the complete A-only, A/B, or compressed A/B
calculation on the caller's stream and can be recorded in a CUDA Graph.
`commitment_view` exposes device pointers to the A image, the stacked B image,
the compressed public payload, and the per-map packed digits and optional
quotients used by an opening. The terminal route exposes its A image for the
caller's terminal transcript binding. Reuse the prepared plan serially and
retain its output view until the following GPU consumer has finished.

For A, `split_inner_matrix` selects the exact two-prime path. It transforms
the input once per prime and shares the transforms across the matrix limbs.
Canonical input uses three balanced 22-bit limbs. The packed recursive
input uses two balanced 33-bit limbs. It recombines each output row before
B reads A's image. Preparation rejects the split when the signed
accumulation bound exceeds the two-prime CRT capacity.

`commitment-check --bench-limbs workload.akcommit 7` compares the original
scratch budget with a 1 GiB budget, then uses the same 1 GiB budget with
matrix limbs. It compares the full-size A image and public commitment
coefficient by coefficient. The additional CUDA events measure the forward
NTT, pointwise products, and inverse NTT plus CRT on one middle A tile.
Use `--commitment-limbs` with `runpod-b300.py --commitment-fixtures` to package
this benchmark.
Use `commitment-check --bench-fold-limbs workload.akcommit 7` and
`runpod-b300.py --commitment-fold-limbs --commitment-fixtures` for the same
comparison on the first recursive commitment with a generated packed witness.

`build/sm_103/commitment-check` compares these outputs against schoolbook
polynomial arithmetic on CPU for synthetic fixtures. It covers unequal B
slices, both compression modes, packed and tensor-packed witnesses, a 2048-point
NTT that requires the fourth CRT prime, and graph replay. `make host-check`
also checks the decomposition and CRT arithmetic without a CUDA device.

### Recursive commitment handoff

[commitment_handoff.cuh](commitment_handoff.cuh) binds a recursive commitment's
device payload into the clear Akita transcript. The terminal successor writes
the A-row prefix and the SHA3-256 digest of the omitted last A block. The
nonterminal path draws the three ring-switch challenge messages with Akita's
pooled fp64 challenge codec and retains the scheduled PoW before each message.
It exposes the packed witness, equality point, and continuing checkpoint via
the existing `Stage1Source`. A separate device operation evaluates the
schedule-provided RHS rows at the ring-switch point and can supply
`Stage2Relation::relation_claim`.

The handoff consumes an already constructed recursive witness. Opening-side
witness material and the remaining relation weights are supplied by the caller.

## Opening components

- `fold_response.cuh` computes the signed negacyclic response for supplied
  sparse fold challenges. It supports canonical coefficients and tight
  signed digits already in physical A-ring order. The block reuses one
  decoded ring plane across all sparse terms. The plan groups input blocks
  within a bounded partial-response allocation.
- `fold_search.cuh` draws the scheduled sparse challenge stream from the
  current transcript and selects the first jointly accepted response on device.
  It preserves the fold-response nonce, scheduled fold challenge PoW, exact
  rank decoding, operator-norm filter, signed bounds, group-wide L2 cap,
  and terminal Golomb–Rice length check. The caller supplies the public
  stream dimensions from the Akita schedule. The exact certified D64 and
  D128 fixed-point roots are included.
- `witness.cuh` composes exact coefficient, signed digit, and negative-bit
  spans in the public `WitnessLayout` order, including alignment gaps. A
  coefficient outside its scheduled digit range causes replay to fail.
- `recursive_fold.cuh` builds a graph that packs the witness, commits and
  binds it, evaluates the ring RHS, and runs Stages 1–3. It skips the stages
  if the prior fold response, binding, or RHS check fails. Ring products and
  quotient rows can be recorded before packing with the commitment NTT/CRT
  kernels. The remaining relation weights and witness span sources are
  device inputs.
- `eor.cuh` reduces a clear singleton Ext2 opening. It emits the column
  partials, scheduled point grind, quadratic sumcheck, and final claim.
  The reduced point includes the zero coordinate at the subfield boundary.
  The final rounds share one kernel once the table fits in one block.
- `terminal.cuh` checks the supplied centered terminal response against
  the caps, encodes the bounded Golomb–Rice payload, and absorbs it into
  the continuing transcript.
- `opening_wire.cuh` assembles completed proof fragments in the supplied
  transcript order, checks their lengths and success flags, and returns
  the proof bytes and length on device.

`coefficient_packing.cuh` produces per-block Ext2 partials, the scalar
opening, D-role digits, and the reduced and high-half products of accepted
fold challenges on device. `ring_weights.cuh` evaluates schedule-supplied
relation terms after the live ring-switch challenge, using the sampled
alpha and tau1.

`opening_graph.cuh` orders the GPU stages given prepared level descriptions.
Each level publishes the opening payload, runs scheduled evaluation
batching and fold-response search, commits the successor, and runs the
selected sumcheck stages. The predecessor still draws its ring-switch
challenges when the successor commitment is A-only.
`terminal_opening.cuh` consumes the final Stage 2 point and witness. It
runs EOR, projects the logical digits into the A ring, publishes the E
prefix and omitted-block digest, searches the terminal response, and
writes its Golomb–Rice payload. The graph assembles the proof on device.

`export-commitment.py --write-opening-layout` exports the typed witness
layout, challenge bounds and transcript work from the upstream fp64
recursive catalog. `opening_layout.cuh` binds that layout to device
material for Z, E, T, the explicit quotient rows and the compression
witness. The commitment kernels can produce D and H as well as the
retained B and F material. `inner_quotient.cuh` produces the A quotient
from the accepted sparse fold and the retained A evaluations.
`reduced_relation.cuh` prepares the singleton evaluation-trace Stage 2
weights on device. `lifted_relation.cuh` prepares the coefficient factor,
Z/E/T and quotient lanes, the coefficient-packing opening terms, and
the sparse compression weights. `scheduled_stage3.cuh` prepares the
setup-product weights using the live Stage 2 point, alpha and tau1. The
catalog supplies the serialized setup-prefix slot and its geometry.
`build_scheduled_opening` assembles these parts and the successor
commitments into one graph from the exported schedule.

`build_dense_opening` accepts the device-resident setup, root commitment
material, polynomial and public claim. The layout supplies the per-fold
storage and matrix geometry. The GPU absorbs the public Akita preamble
and binds the claims as part of the graph. Later commitments, the setup
prefix when required, and all proof buffers are prepared by the entry
point. The root material should come from `prepare_dense_root_commitment`
or include the same retained A/B/F witness material and outer quotients.
The root preamble contains the framed session and instance descriptor and
the root commitment digest.

`commitment-check --opening-layout FILE` checks an exported layout without
starting CUDA. The same applies to
`commitment-check --opening-case-info LAYOUT CASE` for a full fixture.
On a B300, the deterministic 2^21-coefficient fixture produced a proof
identical to the CPU reference and passed the pinned upstream verifier
with the sumcheck-round PoW policy below.
The 2^29-coefficient dense fixture also passed, including its scheduled
Stage 3.

The component tests include coefficient-packing and terminal byte checks
through `sumcheck-check --check-opening-components`. A synthetic opening
graph and terminal successor binding are included in
`commitment-check --binding-oracle binding.akcommit`.

Apply `upstream-sumcheck-no-pow.patch` to the pinned checkout to verify a
proof for the deterministic recursive reference input, whose smallest
admitted root has 21 variables. `--write-opening-reference` generates and
verifies a CPU fixture for comparison.

```sh
python3 export-commitment.py /path/to/akita ./build --write-opening-layout layout.txt --variables 21
python3 export-commitment.py /path/to/akita ./build --write-opening-case opening.akdense --variables 21
build/sm_103/commitment-check --dense-opening layout.txt opening.akdense proof.bin
python3 export-commitment.py /path/to/akita ./build --verify-opening proof.bin --variables 21
```

### Fp64 one-hot commitment and opening

The one-hot root uses the upstream `fp64_onehot` singleton catalog. Each
group of 16 logical coefficients uses one device byte, from 0 to 15 for
the selected coefficient or 255 for an empty group. The root A
commitment fuses batches of eight NTTs with their matrix partial sums.
The first fold uses the alignment of the scheduled challenges to
accumulate in registers. Coefficient packing distributes positions across
warps while consecutive lanes read consecutive index groups. Later folds
use the scheduled recursive witness. Large, narrow A matrices with
packed single-plane inputs use the same checked two-prime NTT and
scratch budget as the tuned dense recursive path. The schedule and proof
parameters come from upstream.

The GPU absorbs the root commitment digest from its own commitment
output. Supply the public transcript prefix and canonical commitment
profile bytes when building the opening plan. The fixture checks the
GPU commitment against the CPU oracle after commit and opening finish.
It reports separate CUDA times and the search time and number of trials
for each fold. Setup and file transfers are outside the timed intervals.

Use the same generated indicator table and opening claim with each of
the direct catalogs for a comparison at 28 variables. The schedules
select their own parameters and recursive folds. Apply the sumcheck Pow
patch to the pinned upstream checkout.

```sh
python3 export-commitment.py /path/to/akita ./build --onehot --variables 28 --write-opening-layout onehot.layout
python3 export-commitment.py /path/to/akita ./build --onehot --variables 28 --write-opening-case onehot.case
python3 export-commitment.py /path/to/akita ./build --matched-dense --variables 28 --write-opening-layout dense.layout
python3 export-commitment.py /path/to/akita ./build --matched-dense --variables 28 --write-opening-case dense.case

build/sm_103/commitment-check --onehot-opening onehot.layout onehot.case onehot.proof
build/sm_103/commitment-check --dense-opening dense.layout dense.case dense.proof
python3 export-commitment.py /path/to/akita ./build --onehot --variables 28 --verify-opening onehot.proof
python3 export-commitment.py /path/to/akita ./build --matched-dense --variables 28 --verify-opening dense.proof
```

### Upstream fixtures and B300 package

```sh
python3 export-commitment.py /path/to/pinned/akita build/commitment-fixtures
./runpod-b300.py --prepare-only --commitment-fixtures build/commitment-fixtures build/commitment-run
```

The exporter generates a real fp64 dense CPU commitment and transcript oracle
using the pinned Akita libraries. The workload fixture resolves the complete
4 GiB fp64 dense recursive catalog entry, including the terminal A-only shape.
The B300 worker checks the public payload and handoff proof bytes against the
upstream fixtures before running the workload. Its schedule and geometry come
from Akita, and its large inputs and public matrix are generated deterministically
on the GPU. It reports the independent matrix preparation time, CUDA Graph
replay timings for A, B and compression, and the allocation delta while the
plan and source are resident. The shared public matrix allocation is reported
separately. The setup transfer and input generation are outside the replay timer.

The package command runs locally. To execute the saved package later, use
`./runpod-b300.py --prepared --pod-id POD_ID build/commitment-run`.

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
test rebinds the device source and replays the same graph. A second wire
proof check covers the combined graph with compressed and raw inputs,
factored and unaligned L2 contributions, and a separate opening trace.
It also checks Stage 3 against a direct product sumcheck and scalar transcript
with zero rounds and with multi-block coefficient or row rounds. The remaining
CUDA tests cover the individual kernels.

For a short check of the Stage 1 path that combines a quadratic range check
with a physical norm, run `build/sm_103/sumcheck-check --check-stage1-norm`.

## Measure Stage 1 through Stage 3

Run the proof checks, then replay the same Stage 1–3 graph with synthetic
device-resident inputs. CUDA events on the graph boundaries report milliseconds
for each stage and the full replay after two warmups.

```sh
build/sm_103/sumcheck-check
build/sm_103/sumcheck-check --bench 20 5 factored
build/sm_103/sumcheck-check --bench 20 5 dense
```

The first number selects the log of the packed witness domain. The second is the
number of timed replays. Both cases enable Stage 3. The memory figure is the
increase in resident device usage from before allocation to after warmup. The
synthetic inputs exercise the graph without requiring an upstream commitment or
ring switch. Timing excludes the CPU oracle and input preparation.

### Run on an existing Runpod B300 Pod

Use a stopped Pod with one B300, SSH access, and a compatible CUDA 13.3 image.
The launcher uploads the prebuilt Linux x86-64 binary, runs the proof checks
and both benchmark cases, and writes the remote output to `benchmark.log`.
The detached local supervisor retries stopping the Pod and checks its final
state in `runpod.log`. The Mac must stay online for the stop request. A stopped
Pod can still incur storage charges.

```sh
./runpod-b300.py --check
./runpod-b300.py --pod-id "$POD_ID" --minutes 15 --witness-log2 20 --replays 5 build/b300-run
```

Use a fresh run directory for each launch. The time budget includes Pod start,
upload, execution, and log retrieval. The remote benchmark has its own deadline
and survives SSH disconnects. The local supervisor collects its log after
reconnection.
