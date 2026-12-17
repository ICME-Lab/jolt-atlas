# Qwen3-0.6B application checks

Build the [application](../../../../qwen3-proof/) and retain the local scratch directory from the [complete reference](../connected-claim/README.md), including its fixed panel, integer states and ordered lists. Use its existing Python environment. From this directory run the following commands.

```sh
set -eu
app=$(cd ../../../../qwen3-proof && pwd)
export RAYON_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$app/prepare.py" "$QWEN/model.safetensors" "$WORK/qwen3-proof/model"
python3 replay.py "$app/target/release/qwen3-proof" "$WORK" "$WORK/panel.csv"
cmp "$WORK/panel.csv" ../../results/shipping/panel.csv
```

Each row hashes every final target H in order as little-endian i32, every leader as an interleaved ID and rounded score in the same encoding, and the predicted IDs. The script compares actual values against the separate implementation. The input and model files remain local. The per-layer bounds come from the converter. Both update bounds use absolute values. The FFN bound adds the two maxima separately. This panel checks inference. Proof trials need a separate reader.

## Original p1001 input and logical counts

From this directory run the following with the local converted model. The example computes exact arithmetic, disclosure and layout counts.

```sh
set -eu
app=$(cd ../../../../qwen3-proof && pwd)
d="$WORK/qwen3-proof"
python3 inventory.py "$d/p1001.json"
pin=$("$app/target/release/qwen3-proof" register "$d/model" "$d/model.reg")
cargo +1.99.1 run --release --locked --manifest-path "$app/Cargo.toml" --example counts -- \
  "$d/model" "$d/model.reg" "$pin" "$d/p1001.json" > "$d/counts.json"
python3 inventory.py "$d/counts.json" "$d/layouts.csv"
```

The [first inventory](../../../../research/observations/O0283-shipping-counts.md) precedes later proof changes. Keep the pinned input for speed comparisons.

## First complete host control

The initial wire and unoptimized allocation strategy are recorded in this revision. Run `smoke.py "$QWEN" "$d/model" "$exe" "$smoke"` with an empty output directory and the local MLX environment. It uses six public hand-written requests and the BF16 weights in that directory. Inspect [smoke.json](../../results/shipping/smoke.json). The logits are from BF16. The integer scores are in units of 1/1024.

Use `$smoke/0`, `$d/525-112.json` and `$d/996-151.json` from the replay as request paths. Run one three-request author and a separate reader. Name the packet files a, b and c respectively in a clean directory. For each role, redirect stdout to author or reader and the combined stderr from `/usr/bin/time -l` and the command to author.log or reader.log. Pass that directory and the output path to `first.py`. The [receipt](../../results/shipping/first.json) records the first integration test on a shared Mac. Concurrent MLX work and a cross-build created memory pressure. Do not use these wall times for ranking.

## Connected CUDA trials

The [pilot](../../results/shipping/pilot/) ran at revision `d5cc65f56`. Retain the exact binary used for any later transfer. Set `work` to the local application scratch from the previous sections with files linux (stripped Linux CUDA binary), public.reg, pin, panel.csv, p1001.json, the replay histories, and the smoke directory. The executable contains the PTX. Set `job` to an empty directory.

```sh
python3 pack.py "$work" "$app" "$job"
```

The compressed bundle holds public requests, the registration, executable and Python helpers. Run its extracted `python3 -Bu h100.py` once under a non-root user in a clean temporary directory with CUDA, NumPy and the retained cache mounted. In this experiment the [volume guard](../volume/README.md) controlled leasing and cleanup. No machine management or credentials are included in the bundle. The first load downloads the fixed public checkpoint, runs the converter and checks both hashes. Subsequent runs retain the converted tiles. Report volume read and subsequent hashing separately. The second read does not guarantee a cold device.

The pilot author processes used three groups of requests. Each wrote a fresh file. The corresponding reader process ran in a separate directory with only paths to the public inputs and proofs. Verify the returned packets a second time with the local `verify` command and save its JSON lines. The pilot uses two local readers, one before and one after removing planner search. Run `python3 receipt.py "$job/results" "$output" "$first" "$second"` on their receipts with this version of the aggregator. The worker retains cases and file hashes. Its receipts in Git omit raw tokens and intermediate values. Time includes all transfers until the file is flushed. GPU peak counts live bytes explicitly allocated by the author. Sum device copies across phases and use max for device memory.

The [second bundle](root.json) adds the fourth positional argument `root.json` to pack.py. It checks byte identity with the pilot and audits both accelerated root operations against the unmodified arithmetic on the first batch. Paired runs set that audit aside. The per-kernel clocks stop before comparison. Whole-proof clocks include every comparison made during that request.
