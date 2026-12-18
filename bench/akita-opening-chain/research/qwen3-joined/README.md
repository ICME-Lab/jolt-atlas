# Joined column and physical high coordinates

Use the pinned Q10 assets and input directory from [the earlier comparison](../qwen3-row-cost/README.md). Keep the release registration, plan for dimensions 23 through 30 and all request tapes. Use a freshly prepared qwen3-proof tree and absolute paths for work, inputs and raw outputs. Run 87 uses the joined column. Run 88 chooses the projected signed exterior from 87 as the control for the high coordinates. The family letters in order are s,t,u,v,w and w,x,y,z.

```sh
set -eu
j="$PWD/bench/akita-opening-chain/research/qwen3-joined"
python3 -B "$j/stage.py" "$PWD/qwen3-proof" "$work/b"
python3 -B "$j/axes.py" "$work/b"
export CARGO_TARGET_DIR="$work/target"
for arm in base tagged projected exterior both model trace joint; do
    (
        cd "$work/b/$arm"
        cargo +1.99.1 clean -p qwen3-proof
        cargo +1.99.1 clean --release -p qwen3-proof
        cargo +1.99.1 fmt --all --check
        cargo +1.99.1 check --locked --tests
        RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
        cargo +1.99.1 nextest run --locked --workspace --test-threads 2
        cargo +1.99.1 build --locked --release --bin qwen3-proof
        cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/b/$arm.reader"
    )
done
python3 -B "$j/job.py" "$work/b" "$inputs" "$work/job87"
python3 -B "$j/job.py" "$work/b" "$inputs" "$work/job88" --axes
```

Each package has a compressed bundle.tar. Extract with tar -xJf into a clean H100 working directory with the verified cache mounted at /workspace/akita-qwen3-v1 and run `python3 -Bu h100.py`. Use the same CUDA environment and cost limits as in the earlier runs. The recorded first bundle also used the optional --cache-four switch, which includes two files for an independent pinned transfer. Omit it for proving alone. It does not change an author. Each run uses a distinct fault-only author. Run the following on the client for 87, then 88 with raw set to the corresponding results directory. Use Python with assertions enabled.

```sh
flag=
if [ "$n" = 88 ]; then flag=--axes; fi
dst="$work/out$n"
export RAYON_NUM_THREADS=3
for option in '' --time; do
    python3 -Bu "$j/audit.py" "$work/b" "$work/job$n" "$raw" "$work/review$n" "$dst" $flag $option
done
python3 -B "$j/summary.py" "$dst"
```

The tables use wall-clock time through the return of each prepared packet. Individual device phases use CUDA events. The vector sweep runs in both orders. Exclude the first two requests of each block, the failure recovery and the first check of every reader block. Keep maxima, minima and the separate setup table. The durations of individual phases need not add to the wall median. All distinct outputs must reproduce their digests and match the trusted results of the earlier independent verification. Tests cover policy, final token, response length, altered and missing fields, lane duplication and substitution of a reader with the wrong domain. For a mismatch the strict form must fail. Device errors with no output are recorded separately.

The test author changes histogram limbs, a negative key, the positive key and label or a complement, then an individual key or weight in the joint tree. The high-coordinate tests also change a physical selector, an opening claim, a delayed Value tag, a logical trace factor, a high challenge or a trace scalar. Compare the unmodified branch of that author to the production path before interpreting any rejection. [Algebra and counts](../../../../research/Akita/HighCoordinates.lean) cover the physical terminal identities subject to authenticated inputs.

## Standalone z example

Use the [archive procedure](../qwen3-row-cost/README.md) with the same public request and authenticated registration. Point raw at the downloaded run 88 results. The builder extracts the tracked application, stages the reductions, checks the CUDA files against the uploaded hashes and uses the checked public setups. No test-only author or model weights enter the archive. The [archive checksum](../../results/qwen3-joined/run88/archive.sha256) and [content checksums](../../results/qwen3-joined/run88/axes.sha256) record this build. The latter also identifies a missing or changed file when build tools differ.

```sh
python3 -B "$j/../qwen3-row-cost/kit.py" "$request" "$inputs/device.reg" "$raw" "$work/b/joint.reader" "$work/qwen3-axes.tar.gz" joint
cd "$work"
tar -xzf qwen3-axes.tar.gz
cd qwen3-axes
shasum -a 256 -c SHA256SUMS
./demo.sh check
```

Follow [the packaged instructions](axes.md) for device generation, unsupported cases and strict policy selection.
