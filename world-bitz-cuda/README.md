# World BitZ CUDA GKR

The stage takes a column-major bit table, row images and the transcript state after the column point. It emits the World GKR records and the factored claim for the next sumcheck. GKR grinding is omitted. The field, coordinate order, messages and Fiat–Shamir order follow [World BitZ](https://github.com/worldfnd/BitZ/tree/266d87fa36328be31482acafd64a14dde6c862d4).

- All buffers are on the device. Supply disjoint input and output ranges and keep them live until the stream completes. Call `prepare_prefix` with the exact bytes absorbed before World samples the column point, including the SHAKE domain block. Call `pack` once for an immutable bit table to reuse its packed form across openings.
- `rebind` updates the graph after its previous launch completes. It keeps the scratch buffers and instantiates a new executable graph if the topology changes.
- Leaves and layers 1 and 2 retain World's compressed 4-bit lookup tables. Dense GPU tiles stay within a split-equality interval. Block results are reduced to field elements before traveling between blocks. Two consecutive upper-product levels can share one pass through their inputs, and the smallest sumcheck rounds stage their folded arrays in shared memory.
- [Flock](https://github.com/succinctlabs/flock/blob/01bb0d458ce0c2bfcaa7ea341bea7334899675e9/cuda-ghash/zerocheck_tail.cuh#L429-L469) supplies the eight-product lookahead and the field arithmetic. CUDA tiling, the two recorded values and SHAKE128 are adapted to World BitZ. The captured reduction, proof write and device challenge follow [Requant's graph design](https://github.com/requant-network/gpu-zk-research/blob/65dd7c00496e50356b05f387313592536882f0ad/cuda/binary_graph.cu).

## Build and check

Use CUDA 13.3 or newer with `clmad` support for the target. Build products are separated by GPU architecture. The verifier needs Rust 1.97 or newer and the pinned World checkout at `../world-bitz-cpu/.upstream`. A vanilla checkout of that revision suffices for the verifier's `Bits100` profile.

```sh
CUDA_ARCH=sm_120 ./check.sh
BITZ_SANITIZE=1 CUDA_ARCH=sm_120 ./check.sh
```

The Rust fixture runs World BitZ's `send_fold` on deterministic packed bits. CUDA absorbs the actual fold bytes, proves GKR and exports the terminal point, target and both weight arrays. The oracle runs World's `gpgkr_verify`, checks the exported claim and checks the challenge after absorbing a shared continuation record. The script compares ordinary and lookahead runs, exercises forced zero coordinates, checks pointer overlap and graph rebinding, and rejects altered exports.

## Measure

```sh
make CUDA_ARCH=sm_120
build/sm_120/gkr-bench 10 12 20 1024 0
build/sm_120/gkr-bench 10 12 20 1024 8192
BITZ_PREPACK=1 build/sm_120/gkr-bench 10 12 20 1024 8192
nsys profile --trace=cuda --cuda-graph-trace=node build/sm_120/gkr-bench 10 12 20 1024 8192
```

Arguments are row log, column log, optional replay count, tail cutoff and lookahead cutoff. The single-block tail uses at most 1024 pairs and two equality intervals per round. Lookahead defaults to zero until a target GPU is measured. A nonzero value enables it only when the planned tiles cover at least the device's SM count. The benchmark reports plan creation, prepack time when requested, optional rebind time and mean graph replay time separately. Nsight's per-node view separates tree and weight generation, dense rounds, lookahead, tail rounds and final weight generation.

## One-session CPU/CUDA campaign

```sh
python3 campaign.py --arch sm_120 --output results/5090 --max-log 28 --shape 12 15 --plan
python3 campaign.py --arch sm_120 --output results/5090 --max-log 28 --shape 12 15
```

Use `--shape ROW_LOG COLUMN_LOG` for deployment shapes and `--cpu-threads N` if CPU affinity alone does not describe the allotted cores. CUDA uses the first visible device. By default the campaign runs three table layouts at coarse sizes, then bisects adjacent measured sizes where there is a CPU/CUDA win/loss, a single-round/lookahead win/loss or a verified-fit/out-of-memory transition. An ambiguous sample leaves a bracket in the report. Tail and lookahead cutoffs are compared at selected large or CPU-competitive cases. Set `--reps`, `--profiles` and `--timeout` before allocating the server to control sampling and profile cost.

The CPU benchmark runs World's product tree, GKR and final factor generation on the host. All comparisons use a native World fold fixture and require byte-for-byte equality of the CUDA export. The CPU and CUDA single-proof wall medians determine the benchmark decision. CUDA event times, queued replay throughput, first-run plan and packing cost, and the resident device-memory delta are saved separately. Resident timings start with ready inputs and end with the factored claim. Transfers, column aggregation and post-GKR proving are outside that interval.

The diagnostic runs use device timestamps to split SHAKE, final reductions and tail arithmetic. When installed, [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/#cuda-graph-trace) adds a separate per-kernel profile for selected configurations. Keep the result directory to retain `campaign.json`, per-case logs and exports, profiler artifacts and `report.md`. Run the same command to resume. Use `--retry-failed` to retry failures or capacity skips. The runner protects against mixing measurements from different inputs, source revisions, toolchains or servers.
