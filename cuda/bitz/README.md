# World BitZ CUDA opening

The stage takes a column-major bit table, row images and the transcript state after the column point. It emits the World GKR records and the factored claim for the next sumcheck. GKR grinding is omitted. The field, coordinate order, messages and Fiat–Shamir order follow [World BitZ](https://github.com/worldfnd/BitZ/tree/266d87fa36328be31482acafd64a14dde6c862d4).

- All buffers are on the device. Supply disjoint input and output ranges and keep them live until the stream completes. Call `prepare_prefix` with the exact bytes absorbed before sampling the column point, including the `bitz/v2` SHAKE domain block and the column binding. Call `pack` once for an immutable bit table to reuse its packed form across openings.
- `rebind` updates the graph after its previous launch completes. It keeps the scratch buffers and instantiates a new executable graph if the topology changes.
- Leaves and layers 1 and 2 retain World's compressed 4-bit lookup tables. Dense GPU tiles stay within a split-equality interval. Block results are reduced to field elements before traveling between blocks. Two consecutive upper-product levels can share one pass through their inputs, and the smallest sumcheck rounds stage their folded arrays in shared memory.
- The leaf layer looks up its folded values from the packed leaves in rounds two and three. The tables are shared across columns and reuse scratch from finished work. The main arena stays at one quarter of the input bit count in field elements.
- [Flock](https://github.com/succinctlabs/flock/blob/01bb0d458ce0c2bfcaa7ea341bea7334899675e9/cuda-ghash/zerocheck_tail.cuh#L429-L469) supplies the field arithmetic. CUDA tiling, the two recorded values and SHAKE128 are adapted to World BitZ. The captured reduction, proof write and device challenge follow [Requant's graph design](https://github.com/requant-network/gpu-zk-research/blob/65dd7c00496e50356b05f387313592536882f0ad/cuda/binary_graph.cu).

## Build and check

Use CUDA 13.3 or newer with `clmad` support for the target. Build products are separated by GPU architecture. The verifier needs Rust 1.97 or newer and uses the World BitZ and Flock subtrees. Run these commands from `cuda/bitz/`.

```sh
CUDA_ARCH=sm_120 ./check.sh
BITZ_SANITIZE=1 CUDA_ARCH=sm_120 ./check.sh
```

The Rust fixture runs World BitZ's `send_fold` on deterministic packed bits. CUDA binds the ordered folds through BLAKE3, proves GKR and exports the terminal point, target and both weight arrays. The oracle runs World's `gpgkr_verify`, checks the exported claim and checks the challenge after absorbing a shared continuation record. The script compares raw and prepacked inputs, exercises forced zero coordinates, checks pointer overlap and graph rebinding, and rejects altered exports.

## Measure

```sh
make CUDA_ARCH=sm_120
build/sm_120/gkr-bench 10 12 20 1024
BITZ_PREPACK=1 build/sm_120/gkr-bench 10 12 20 1024
nsys profile --trace=cuda --cuda-graph-trace=node build/sm_120/gkr-bench 10 12 20 1024
```

Arguments are row log, column log, optional replay count, and tail cutoff. The single-block tail uses at most 1024 pairs and two equality intervals per round. The benchmark reports plan creation, prepack time when requested, optional rebind time and mean graph replay time separately. Nsight's per-node view separates tree and weight generation, dense rounds, tail rounds and final weight generation.

## GPU commitment

The commitment graph encodes a device-resident packed witness, builds the
initial BLAKE3 Merkle tree and binds the root and PCS parameters to the
supplied device transcript. The 100-bit profile also samples the initial
OOD point, evaluates the witness there and absorbs its one proof message.
The plan exposes the codeword, tree and continuing transcript on device.

```sh
oracle=oracle/target/release/bitz-cuda-oracle
"$oracle" prepare-commitment-domain /tmp/bitz-commit.domain
build/sm_103/gkr-bench --commit 13 7 100 0 5 /tmp/bitz-commit.domain /tmp/bitz-commit
"$oracle" verify-commitment /tmp/bitz-commit 13 7 0 100
build/sm_103/gkr-bench --commit 14 21 128 0 5 /tmp/bitz-commit.domain
```

The benchmark reports graph and twiddle setup separately from the first and
repeated commitment launches. Inputs are resident before measurement. The
optional export and World BitZ comparison are outside the timing.

## Column fold and GKR

Set `Inputs::columns` to run the integer column fold in the same CUDA graph as GKR. Supply the
original column-major bit table, canonical row exponents, the opening transcript after binding the
public statement, and a fixed-base table of 16 windows with 256 entries each. The graph writes the
16-byte column records, builds the row images, absorbs the ordered BLAKE3 binding, and passes the
resulting transcript and column challenges to GKR. Each replay packs the same original table for GKR.
The column reduction borrows the GKR arena before the tree is built. Column records and GKR outputs stay on device. The columns fixture uses the World
transcript domain and deterministic inputs to check this boundary in isolation.

```sh
oracle/target/release/bitz-cuda-oracle prepare-columns /tmp/bitz-cols 14 7 4
BITZ_OPENING_COLUMNS=1 build/sm_103/gkr-bench 14 7 20 1024 /tmp/bitz-cols /tmp/bitz-gkr
oracle/target/release/bitz-cuda-oracle verify-columns /tmp/bitz-gkr
```

`verify-columns` checks the companion `/tmp/bitz-gkr.columns` file against World and verifies the
GKR proof, column challenges and continuing transcript with the same fixture. A CUDA profile of
this command separates `column_tiles`, `column_totals`, `column_row_images`, and `column_challenges`.

## Opening through the Flock handoff

Use `Outputs::post` and `Outputs::ring` to extend the column and GKR graph through the
opening prefix. Supply the encoded public statements through the factor lengths and
the MLE point length, respectively. A profile with an initial OOD claim supplies
its point and evaluation to the ring stage. The graph emits World round records and
ring claims, continues SHAKE128 on device, and keeps the two claim status flags in
device state. Both flags must be valid when using the resulting handoff.

The post-GKR graph projects the original column-weighted bit table onto rows using
the packed layout already generated by GKR. Row sumcheck rounds then work on two
row-sized arrays. After the row point is fixed, the graph contracts the original
packed witness across rows. It keeps the 128 bit-position values per column when
traffic for the contraction and its partials fits within a packed read. A single
tile writes directly to the retained buffer. When the graph streams the claims, it
writes only the column evaluations and rereads the witness after the column point
is available.
Each sumcheck axis fuses folding with the next coefficients and finishes in one block.

The ring stage reduces its 128 claims to the packed target and basis, including OOD
when supplied. The original packed witness is still `Inputs::bits`, and
`ring_basis(plan)` exposes the device basis after replay, until the next replay or
destruction of the plan. The caller also receives `RingState` with the target and
the continuing transcript. A caller supplies the initial commitment data when
launching the Ligerito graph. Projection scratch, retained values, and the final
basis share the GKR arena.

After column totals, a separate stream hashes their ordered little-endian bytes
with BLAKE3. The final reduction and sampling share one CUDA kernel. Only the
column binding (label, count, digest) reaches SHAKE128. The graph joins that
stream after packing and building the product tree. Generate fixtures and reference exports with the vendored CPU prover. Row
projection shares the low-coordinate table across the column tiles.

```sh
oracle=oracle/target/release/bitz-cuda-oracle
"$oracle" prepare-columns-compact /tmp/bitz-cols 16 7 0
"$oracle" prepare-post-statement /tmp/bitz-post 16 7 100
"$oracle" prepare-ring-statement /tmp/bitz-ring 16 7 0 100
BITZ_OPENING_COLUMNS=1 BITZ_POST_STATEMENT=/tmp/bitz-post BITZ_RING_STATEMENT=/tmp/bitz-ring \
    build/sm_103/gkr-bench 16 7 1 1024 /tmp/bitz-cols /tmp/bitz-gkr
"$oracle" verify-ring /tmp/bitz-gkr /tmp/bitz-ring
```

`verify-ring` compares all post coefficients and challenges with World Rust. It
also compares all ring claims, batching challenges, packed basis, target, and
continuation with the pinned Flock reduction. `check.sh` covers both retention
and streaming, with and without OOD.

## Ligerito opening

Supply `BITZ_LIGERITO_INPUT` alongside the column, post-GKR and ring fixtures.
The oracle's `prepare-ligerito FILE ROW_LOG COLUMN_LOG PATTERN 128` builds
the reusable initial codeword and Merkle tree using the pinned CPU Flock. Use
profile `128` for the post-GKR and ring fixtures as well. This opening uses
unique decoding, the World 128-bit profile's query counts and fold grinding,
and zero query grinding. The benchmark rejects old Ligerito fixtures.
These inputs are uploaded before timing. The opening borrows the tail of the
prefix arena after ring switch. Its CUDA Graph keeps SHAKE128, folded vectors,
recursive commitments, query sampling and PoW attempts on the device.

For large inputs use `prepare-ligerito-config` with the same arguments. The
benchmark then generates the identical L0 codeword and Merkle tree once on the
GPU. It reports that setup separately from the opening, and uploads only the
configuration and standard prefix fixtures.

With an export prefix, `verify-ligerito PROOF RING_STATEMENT` compares the
reduced opening records and subsequent challenge with the pinned World/Flock
CPU prover. The benchmark fixtures test the CUDA handoff at the reduced claim.
The `.ligerito` export contains the opening records for this comparison.
Callers can access those same device records through `ligerito_records` and
`ligerito_opening`. Sample timings show the prefix and Ligerito separately.

The additive NTT CUDA headers are from [Flock d5050a6](https://github.com/succinctlabs/flock/tree/d5050a6baaccec3270c0609dd74c9f8d75dd5f24/cuda-ghash)
with stream-aware forward launches. The transpose skips the zero windows of
the initial sparse input, then runs the remaining layers on the full domain.

## Benchmark results

[Maximum-size opening on B300](benchmarks/b300-ligerito-max/report.md).
- [Full GPU commitment and fold-only opening on B300](benchmarks/b300-commitment.md).
