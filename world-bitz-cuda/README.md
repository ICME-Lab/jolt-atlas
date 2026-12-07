# World BitZ CUDA GKR

The stage takes a column-major bit table, row images and the transcript state after the column point. It emits the World GKR records and the factored claim for the next sumcheck. GKR grinding is omitted. The field, coordinate order, messages and Fiat–Shamir order follow [World BitZ](https://github.com/worldfnd/BitZ/tree/266d87fa36328be31482acafd64a14dde6c862d4).

- All buffers are on the device. Supply disjoint input and output ranges and keep them live until the stream completes. Call `prepare_prefix` with the exact bytes absorbed before World samples the column point, including the SHAKE domain block. Call `pack` once for an immutable bit table to reuse its packed form across openings.
- `rebind` updates the graph after its previous launch completes. It keeps the scratch buffers and instantiates a new executable graph if the topology changes.
- Leaves and layers 1 and 2 retain World's compressed 4-bit lookup tables. Dense GPU tiles stay within a split-equality interval. Block results are reduced to field elements before traveling between blocks. Two consecutive upper-product levels can share one pass through their inputs, and the smallest sumcheck rounds stage their folded arrays in shared memory.
- The leaf layer recomputes its first fold from packed leaves in round three. This halves the main arena from one half to one quarter of the input bit count in field elements.
- [Flock](https://github.com/succinctlabs/flock/blob/01bb0d458ce0c2bfcaa7ea341bea7334899675e9/cuda-ghash/zerocheck_tail.cuh#L429-L469) supplies the field arithmetic. CUDA tiling, the two recorded values and SHAKE128 are adapted to World BitZ. The captured reduction, proof write and device challenge follow [Requant's graph design](https://github.com/requant-network/gpu-zk-research/blob/65dd7c00496e50356b05f387313592536882f0ad/cuda/binary_graph.cu).

## Build and check

Use CUDA 13.3 or newer with `clmad` support for the target. Build products are separated by GPU architecture. The verifier needs Rust 1.97 or newer and the pinned World checkout at `../world-bitz-cpu/.upstream`. A vanilla checkout of that revision suffices for the verifier's `Bits100` profile.

```sh
CUDA_ARCH=sm_120 ./check.sh
BITZ_SANITIZE=1 CUDA_ARCH=sm_120 ./check.sh
```

The Rust fixture runs World BitZ's `send_fold` on deterministic packed bits. CUDA absorbs the actual fold bytes, proves GKR and exports the terminal point, target and both weight arrays. The oracle runs World's `gpgkr_verify`, checks the exported claim and checks the challenge after absorbing a shared continuation record. The script compares raw and prepacked inputs, exercises forced zero coordinates, checks pointer overlap and graph rebinding, and rejects altered exports.

## Measure

```sh
make CUDA_ARCH=sm_120
build/sm_120/gkr-bench 10 12 20 1024
BITZ_PREPACK=1 build/sm_120/gkr-bench 10 12 20 1024
nsys profile --trace=cuda --cuda-graph-trace=node build/sm_120/gkr-bench 10 12 20 1024
```

Arguments are row log, column log, optional replay count, and tail cutoff. The single-block tail uses at most 1024 pairs and two equality intervals per round. The benchmark reports plan creation, prepack time when requested, optional rebind time and mean graph replay time separately. Nsight's per-node view separates tree and weight generation, dense rounds, tail rounds and final weight generation.

## Column fold and GKR

Set `Inputs::columns` to run the integer column fold in the same CUDA graph as GKR. Supply the
original column-major bit table, canonical row exponents, the opening transcript after binding the
public statement, and a fixed-base table of 16 windows with 256 entries each. The graph writes the
16-byte column records, builds the row images, absorbs the records in column order, and passes the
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

## Post-GKR sumcheck

Attach `Outputs::post` to the graph to continue from GKR through the World inner-product
sumcheck. Supply the encoded statement prefix through both factor lengths. The graph hashes the
canonical row and column weights in BLAKE3 derive-key mode, and continues World SHAKE128 from GKR.
It writes the regular two-coefficient round records, then the final evaluation. The post state
provides the evaluation point, evaluation, continuation transcript, and device claim status.
Consume the result only when `valid` is set. The same original bit table feeds GKR and this stage.

The graph uses packed bits through the first five rounds, writes the folded values into the
GKR arena during round six, and folds those values in place. Row and column factors are stored
separately. The graph overlaps the first packed reduction with the statement digest and finishes
the small rounds in one block. This stage's profiling kernels have the `post_` prefix.

```sh
oracle/target/release/bitz-cuda-oracle prepare-columns /tmp/bitz-cols 13 7 0
oracle/target/release/bitz-cuda-oracle prepare-post-statement /tmp/bitz-statement 13 7
BITZ_OPENING_COLUMNS=1 BITZ_POST_STATEMENT=/tmp/bitz-statement \
    build/sm_103/gkr-bench 13 7 1 1024 /tmp/bitz-cols /tmp/bitz-gkr
oracle/target/release/bitz-cuda-oracle verify-post /tmp/bitz-gkr
```

The post fixture supplies a test root and World PCS parameters. The oracle compares every
coefficient, challenge, the evaluation and the continuation challenge with World Rust.

For a single rental, set `BITZ_POST_GKR_DIAGNOSTICS=1` on the launcher or pass `--post-gkr` to
`gpu-diagnostics.py`. Prepare these fixtures locally. The compact form reconstructs the same
deterministic row exponents on the device before the measured graph runs.

```sh
for geometry in "13 7" "8 12" "20 12" "25 7" "21 13" "21 14"; do
    read -r t s <<< "$geometry"
    oracle/target/release/bitz-cuda-oracle prepare-columns-compact "fixtures/b300/r${t}-c${s}-columns.bin" "$t" "$s" 0
    oracle/target/release/bitz-cuda-oracle prepare-post-statement "fixtures/b300/r${t}-c${s}-post.bin" "$t" "$s"
done
oracle/target/release/bitz-cuda-oracle prepare-post-reference fixtures/b300/r13-c7-post-reference.bin 13 7 0
oracle/target/release/bitz-cuda-oracle prepare-post-reference fixtures/b300/r8-c12-post-reference.bin 8 12 0
```

The two small cases must match the precomputed World records before any large case runs.
The campaign measures the same six inputs with and without the post stage before spending time on
profiles. It preserves both small integrated proofs for local World verification and checks that
each paired run reaches the same GKR target. Separate diagnostic replays record all post round
timestamps even if the profiler cannot export its trace. The digest time can overlap the first
packed round. Large runs only copy summary scalars to the host. The campaign retains raw Nsight
traces when conversion needs to run on a separate machine.

## One-session CPU/CUDA campaign

Prepare the deterministic World fixtures on the CPU before starting a rental. For example, to sweep through `2^32` and include two large representative shapes:

```sh
python3 campaign.py --output results/b300 --fixtures fixtures/b300 --prepare-only \
  --max-log 32 --shape 21 13 --shape 21 14
```

Copy the prepared fixture files to the server. Run the same shape selection on the B300 host:

```sh
python3 campaign.py --arch sm_103 --output results/b300 --fixtures fixtures/b300 \
  --max-log 32 --shape 21 13 --shape 21 14 --budget-minutes 60
```

By default the campaign compares native World CPU with single-round CUDA across the coarse sizes and fills gaps at observed win/loss or VRAM boundaries. It repeats packing at one selected shape and profiles one configuration. Pass `--full` to compare all variants, tune the cutoffs and collect batch throughput. `--reps`, `--cpu-reps`, `--large-cpu-reps`, `--large-log` and `--profiles` control sampling independently. The default CPU baseline is one first run plus three warm runs, dropping to one warm run from `2^32`. The report marks one-sample warm baselines as provisional. Keep the CPU benchmark on the GPU host for a directly comparable wall time. CUDA uses the first visible device.

The CPU baseline runs World's product tree, GKR and final factor generation. CUDA exports must match the CPU export byte for byte. Resident timings start with ready inputs and end with the factored claim. Input transfer, column aggregation and post-GKR proving are outside that interval. Diagnostic launches split SHAKE, final reductions and tail arithmetic. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/#cuda-graph-trace) adds per-kernel data when installed.

The 60-minute limit covers the campaign and its child processes. Completed cases, raw logs and the report stay in the result directory. Repeat the command to resume and give the resumed campaign a fresh time budget. Use `--retry-failed` to retry execution failures or capacity skips. The time limit stops measurement processes. Pod billing continues until the Pod is stopped. A fixture absent from the supplied directory is generated on demand for that shape.

## Stop the Runpod rental automatically

Launch the rental through `python3 runpod-run.py RUN_DIR WORKLOAD -- CREATE_FLAGS...`. The launcher detaches from the terminal and keeps the Mac awake against idle sleep. Supply the flags for `runpodctl pod create` and an executable local workload that uses `BITZ_POD_ID` to connect, run the campaign and copy results into `BITZ_RUN_DIR`. Keep time for the result transfer within the rental limit.

To reuse a stopped Pod, run `python3 runpod-run.py --pod-id POD_ID RUN_DIR WORKLOAD`. The launcher starts and stops that Pod ID. If the GPU on that host is unavailable, the run fails without creating a replacement Pod. The workload uploads its input and binaries again after each start.

The launcher starts the 60-minute clock before creation and requests a stop when the workload returns, fails or reaches the deadline. It retries failed stop requests and records the Pod status in `RUN_DIR/runpod.log`. Check that log for confirmation. The Mac must stay on and able to reach Runpod. Stop ends GPU charges. Any attached persistent storage remains billable.

For the GPU-only B300 campaign, use `./runpod-b300.py` as the workload. Place prepared World fixtures under `world-bitz-cuda/fixtures/b300` in `RUN_DIR/input.tar.zst`, the current `world-bitz-cuda` source in `RUN_DIR/source.tar.gz`, and a prebuilt Linux x86-64 `gkr-bench` for `sm_103` at the root of `RUN_DIR/b300-linux-amd64.tar.gz`. Build the executable on a separate machine using Ubuntu 24.04 and CUDA 13.3. Choose a compatible CUDA image with SSH and Zstandard support and expose `22/tcp`. Shapes without a World fixture use the benchmark's deterministic GPU-generated inputs. The workload reserves the last two minutes for downloading logs, reports and a small World-format proof to `RUN_DIR/results.tar.gz`.

Set `BITZ_GKR_DIAGNOSTICS=1` on the local launcher to collect the diagnostic campaign in one rental. Build with `make CUDA_ARCH=sm_103 NVCCFLAGS="-O3 -std=c++17 -lineinfo"`. The campaign measures the adopted reduced-memory path and compares a smaller tail cutoff on selected shapes. It compares full proof export hashes on identical inputs, traces one baseline graph replay per shape, and uses Nsight Compute on selected launches if hardware counters are accessible. The small proof is in `r13-c7/baseline.bin`. Include the World fixture `r13-c7-p0.bin` to verify it off the GPU host. Other inputs can be synthetic to avoid uploading large fixtures. Timings and traces are collected separately.

Set `BITZ_OPENING_COLUMNS=1` on the launcher to measure the column fold and GKR together.
Place one `prepare-columns` fixture for each diagnostic shape under `fixtures/b300`,
named `r{row_log}-c{column_log}-columns.bin`. The campaign checks them before running
any benchmark. The retained small proof and its `.columns` companion can be checked
together with `verify-columns`.
