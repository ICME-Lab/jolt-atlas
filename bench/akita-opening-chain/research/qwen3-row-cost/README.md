# Measuring Qwen3 proof size on an H100

See [the experiment](../../../../specs/qwen3-row-cost.md), [the equations](../../../../research/intents/I0613-row-cost.md), [the first measurements](../../../../research/observations/O0319-row-cost.md) and [the final read](../../../../research/observations/O0320-final-read.md). These cumulative patches apply to a scratch copy of the standalone Qwen3-0.6B device author and device reader at 304cb4670. The staging step also accepts the same tree with the invariant sum hoisted and the division-free reader, and reverses those edits for the first timing control. They change the transcript domains. The original application and the pinned registration remain the control. Run from the repository root. The small summary needs only the published data.

```sh
base=bench/akita-opening-chain
b=$base/research/qwen3-row-cost
for run in run70 run72 run73 run74 run76 run78 run79
do
  python3 -B "$b/summary.py" "$base/results/qwen3-row-cost/$run"
done
```

## Private reproduction

Use the [run 69 inputs](../qwen3-soundness/README.md), including the native plan for sizes 23 through 30 and the original verified packets. The input directory contains the request tapes, pin, device.reg, plan and bench.json. The review file contains the original run66 JSON request paths as in the [packet controls](../qwen3-packet/README.md). The original H100 packet hashes are fixed. Reusing their local copies is permitted only after checking the rerun digests. The raw packets, native objects, weights and account details stay outside Git.

Use absolute paths for work, inputs, review, old and raw. Use a fresh work directory. The build requires the prepared standalone dependencies, Rust 1.99.1, Python 3 with NumPy, Zstandard CLI and Git.

```sh
set -eu
app=$PWD/qwen3-proof
export CARGO_TARGET_DIR="$work/target" CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3
mkdir -p "$work"
python3 -B "$b/stage.py" "$app" "$work/control"
(
  cd "$work/control"
  cargo +1.99.1 build --release --locked --bin qwen3-proof
  cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/control.reader"
)
set --
for arm in center interval factored final
do
  set -- "$@" "$arm"
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job70"
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job72" final
```

The scratch workspace omits CPU examples that consume the original public row arrays. The four experimental readers require the device route. Unpack bundle.tar as xz in a fresh directory on the prepared H100 worker. Run python3 -Bu h100.py there as the unprivileged worker under the normal time and idle guards with the matching volume mounted at /workspace/akita-qwen3-v1. The worker checks inputs.sha256 and the cached setups before compiling. It refuses any differing control or nondeterministic duplicate. In run 70 five of the six regenerated faults flip a new row word or an interval word. The last flips the rotation guard. In run 72 the three faults alter the auxiliary comparison, its norm and the reported distance. These experiments have a test hook added by job.py outside the patches. For each run number (70 then 72) set raw to its own retrieved results directory. Run 72 uses the earlier factored hash as an additional reference.

```sh
dst=$base/results/qwen3-row-cost/run$number
meta=$work/job$number/source
python3 -B "$b/collect.py" "$work/job$number" "$raw" "$dst"
python3 -B "$b/read.py" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$work/verified$number" "$dst"
python3 -B "$b/reader_time.py" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$dst"
python3 -B "$b/summary.py" "$dst"
python3 -B "$b/transport_rows.py" "$meta" "$inputs" "$old" "$raw" "$dst"
python3 -B "$b/challenges.py" "$app" "$meta" "$review" "$inputs" "$old" "$raw" "$work/draws$number" "$dst"
python3 -B "$b/prices.py" "$work/draws$number" "$dst"
```

The last two commands use fresh instrumented copies and the earlier [application schedule](../qwen3-soundness/ledger.py) and [group charges](../qwen3-soundness/owners.py). The line identifiers are stable ledger keys. Only cursor, incoming bytes and draw length are observed in the instrumented copies. The price is conditional on the earlier ideal application assumptions. The offline transport command processes already verified bytes and has no resource limits for untrusted input.

After run 72 the separate verifier comparison uses the same packets and fresh readers. Keep the original readers from the loop for the unoptimized controls. The optimized copies are built by applying cached.patch last. Use a fresh work directory for any new timing campaign.

```sh
python3 -B "$b/columns.py" "$app" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$dst"
```

## Dictionary check

After the crossed sum test, retain its optimized readers for the control. Both variants below cache the causal sums. The new one also applies projective.patch. The extra tests in that patch do not change the release executable. The original application and the two experiments use identical packet files in both modes.

```sh
python3 -B "$b/columns.py" "$app" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$dst" terminal
clang++ -std=c++20 -O3 -Wno-return-type "$b/terminal.cpp" -o "$work/core"
"$work/core" >"$work/core.csv"
cmp "$dst/terminal-core.csv" "$work/core.csv"
```

The C++ operation counter renames the original main function in the [older benchmark](../dual-evaluation/verify.cpp) without calling it. Cutoff controls the switch to a quadratic product in the transposed routine. Check the synthetic regular and pole cases against the [17-block count and full reader results](../../../../research/observations/O0322-rational-runs.md). The reader uses the projective algorithm over the entire table.

## Run 73

Use another absolute work directory and the same environment and inputs. Apply the earlier patches in order and put both reader optimizations last on every arm. Rebuild after touching the source since the scratch copies can have identical package names and timestamps.

```sh
set -- center interval factored
for arm in final box four eight
do
  set -- "$@" "$arm"
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@" cached projective
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job73" columns
```

Follow the guarded device and collection procedure above with number=73. The control matches the three common final digests from run 72. The five regenerated disagreements in the eight-plane test use [the test-only author hook](job.py). Cases 1–3 alter the coarse value, a selected high and its low word before the stack source is populated. Cases 4–5 alter only the histogram input after populating the stack source. Compare [the measured outcomes](../../../../research/observations/O0325-selected-channels.md), including strict rejection and sparse fallback. The direct one-position example exercises the short opening path. None of the 18 baseline tapes uses a direct small Q/K divisor.

## Run 74

Use another fresh work directory. Use the four-plane control with its two reader optimizations. The next patch uses the [complementary factors](../../../../research/Akita/DyadicHead.lean) and the [contracted equations](../../../../research/Akita/HeadFold.lean).

```sh
set -- center interval factored final box four cached projective
for arm in four hidden
do
  if [ "$arm" = hidden ]; then set -- "$@" hidden; fi
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/endpoints.py" "$work/hidden" "$work"
cmp "$work/endpoints.csv" "$base/results/qwen3-row-cost/run74/endpoints.csv"
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job74" hidden
```

Follow the collection procedure with number=74. Include the [endpoint check](endpoints.py) since the 18 reference histories do not use small direct head divisors. The host program compiles the integer routines from the staged device source under Clang with undefined behavior checks. The two observations are separate. One exercises the complete interval table. The [other](../../../../research/observations/O0326-hidden-heads.md) tests the device proofs with fresh independent readers. Eleven regenerated proofs with inconsistent values use the short history and the test-only hook in job.py.

## Run 76

Use a fresh work directory and the same environment. A restart attempt for run 75 stopped before any experiment. The unchanged bundle ran on a replacement worker.

```sh
set -- center interval factored final box four cached projective hidden
for arm in hidden slack
do
  if [ "$arm" = slack ]; then set -- "$@" slack; fi
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/bands.py" "$work/slack" "$work"
cmp "$work/bands.csv" "$base/results/qwen3-row-cost/run76/bands.csv"
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job76" slack
```

Follow the guarded device and collection procedure with number=76. Run the earlier [slack control](../qwen3-packet/README.md) first or keep its saved CSV and the [run 74 reader results](../../results/qwen3-row-cost/run74/verified.csv). The host band check exercises both score inequalities and the two encoding strips independently of actual state reachability. The two tests changing the shifted J use vfresh because it has a nonempty predecessor correction. Compare [the full results](../../../../research/observations/O0327-direction-slack.md).

## Run 78

Use another empty work directory. A declined restart on attempt 77 did not run the bundle. The same bundle completed on a new GPU. Reproduce [the two list baselines](../../../../research/observations/O0330-priced-gaps.md) first or keep the gate-gaps and size CSVs in qwen3-packet and the tails-steps and tails-copies CSVs in qwen35-transfer.

```sh
set -- center interval factored final box four cached projective hidden
for arm in slack price gaps
do
  set -- "$@" "$arm"
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job78" gaps
```

Follow the same collection procedure with number=78 and a 512 MiB local fetch limit. The two family i readers have identical source and the run reused the same binary. The third reader checks the family j encoding. In addition to verification, read.py checks every list against run 69, all common control digests against run 76 and both signed counts at each prediction. The top-twenty evaluation controls include mismatches. Verification and strict matching are distinct tests.

## Local compact kit

Use [kit.py](kit.py) to create a portable CUDA and reader source archive with the public 1,001-prediction example from run 78. The build requires the prepared original Qwen3 application and the separately staged gaps reader from the previous section. Use the public request with digest `2cb5ffd04633066525d4d11931adcc1bd304054a32ebfcbc660fbbd7cbd662f1`. The script checks that request and the registration, verifies all three proofs and uses only the tracked application sources, the family j patches and specifically listed public build assets. It excludes private histories, model weights, test hooks and local build products. The [manifest](../../results/qwen3-row-cost/run78/compact.sha256) covers the extracted kit before compiling.

```sh
kit=$app/build/qwen3-compact
python3 -B "$b/kit.py" "$request" "$inputs/device.reg" "$raw" "$work/gaps.reader" "$kit.tar.gz"
tar -xzf "$kit.tar.gz" -C "$app/build"
(
    cd "$kit"
    shasum -a 256 -c SHA256SUMS
    ./demo.sh check
)
```

See the [kit instructions](compact.md) for H100 use. The 78 test binary additionally had a controlled fault hook. The three included packets have no such mutation. The old standalone application continues to use its own formats.

## Run 79 and the committed counts kit

Use [the count design](../../../../research/intents/I0626-count-planes.md), a fresh work directory and the same inputs as for run 78. Keep the verified j hashes from run 78. Build the two independent reader copies as in the run 78 loop, with the following arm list.

```sh
set -- center interval factored final box four cached projective hidden slack price
for arm in gaps counts
do
  set -- "$@" "$arm"
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job79" counts
```

The two timed CUDA authors use exactly the clean source trees. A separate executable supplies the sixteen fault controls. Run the guarded device and collection commands with number=79 and [count_read.py](count_read.py) in place of read.py. The verifier comparison also checks the count bitmaps, native size variation, product and trace phase lengths, paired boundaries and all j reference digests. See [the resulting comparison](../../../../research/observations/O0334-count-planes.md).

Use the same public request as for the compact kit. The extra counts argument selects the [k reader and CUDA author](counts.md). The [k manifest](../../results/qwen3-row-cost/run79/counts.sha256) covers the payload of the archive before compilation.

```sh
kit=$app/build/qwen3-counts
python3 -B "$b/kit.py" "$request" "$inputs/device.reg" "$raw" "$work/counts.reader" "$kit.tar.gz" counts
tar -xzf "$kit.tar.gz" -C "$app/build"
(
    cd "$kit"
    shasum -a 256 -c SHA256SUMS
    ./demo.sh check
)
```

## Run 80 and two Gate kits

The [Gate comparison](../../../../research/observations/O0340-gate-cover.md) uses the same input directory, original request review, run 69 proofs and public example. Preserve the verified k digests from run 79 and the [offline block prices](../../results/qwen3-packet/cover-prices.csv). In the reader loop above start with the following and run the same body including the cumulative stage, rustfmt, Clippy, nextest and release build.

```sh
set -- center interval factored final box four cached projective hidden slack price gaps
for arm in counts cover tree
do
  set -- "$@" "$arm"
  python3 -B "$b/stage.py" "$app" "$work/$arm" "$@"
  (
    cd "$work/$arm"
    touch src/lib.rs
    cargo +1.99.1 fmt --all --check
    RUSTFLAGS="-D warnings" cargo +1.99.1 clippy --locked --workspace --all-targets
    cargo +1.99.1 nextest run --locked --workspace --test-threads 2
    cargo +1.99.1 build --release --locked --bin qwen3-proof
    cp "$CARGO_TARGET_DIR/release/qwen3-proof" "$work/$arm.reader"
  )
done
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job80" tree
```

Run the guarded H100 procedure and the seven collection commands above with number=80. Substitute [cover_read.py](cover_read.py) for read.py. The three timed programs have no fault hook. The fourth author supplies the 20 disagreement cases. The reader independently re-encodes the dictionary and checks the complete frame with the actual native suffix sizes. The two new families each have their own packet and challenge domains.

```sh
for arm in cover tree
do
    name=gate
    if [ "$arm" = tree ]; then name=tree; fi
    kit="$app/build/qwen3-$name"
    python3 -B "$b/kit.py" "$request" "$inputs/device.reg" "$raw" "$work/$arm.reader" "$kit.tar.gz" "$arm"
    tar -xzf "$kit.tar.gz" -C "$app/build"
    (
        cd "$kit"
        shasum -a 256 -c SHA256SUMS
        ./demo.sh check "$work/$arm.reader"
    )
done
```

See the [direct reader](gate.md) and the [tree reader](tree.md) for the three profile choices and CUDA instructions. The kits have separate [direct](../../results/qwen3-row-cost/run80/gate.sha256) and [tree](../../results/qwen3-row-cost/run80/tree.sha256) file digests. No model is included.

## One product tree for marked comparison words

For [run 81](../../../../research/observations/O0342-merged-words.md) use a new scratch directory. Stage the cover as above. Add a second stage with one additional patch.

```sh
layers='center interval factored final box four cached projective hidden slack price gaps counts cover'
python3 -B "$b/stage.py" "$app" "$work/cover" $layers
python3 -B "$b/stage.py" "$app" "$work/wide" $layers wide
```

Use the same serial reader checks for cover and wide. Prepare the job with the following arguments.

```sh
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job81" wide
```

Use the guarded H100 procedure and collection commands with number=81, replacing read.py by [wide_read.py](wide_read.py). The mixed families require the checked-in [prior estimate](../../results/qwen35-transfer/wide-merge.csv) and run 80 control data. The protocol is [specified here](../../../../specs/qwen3-wide-words.md). The third binary is for negative controls only. The two alternative 129-source reductions must reproduce the original receipt digest exactly.

Package with arm=wide and name=wide in the preceding extraction and verification recipe. The [family n kit](wide.md) has a [separate manifest](../../results/qwen3-row-cost/run81/wide.sha256). Match the required profile in advance. No model weights or account configuration belong in the archive.

## One byte for regular direction rows

For [run 83](../../../../research/observations/O0345-hidden-stride.md) use clean directories. The offline forecast and the independent byte reconstruction both require run 69 including its saved reader reports. Set verify to that report directory. Use the serial reader checks above on wide and stride.

```sh
layers='center interval factored final box four cached projective hidden slack price gaps counts cover wide'
python3 -B "$b/stage.py" "$app" "$work/wide" $layers
python3 -B "$b/stage.py" "$app" "$work/stride" $layers stride
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job83" stride
```

Collect the same guarded comparison with number=83. The negative controls use a separate author. Run [the independent check](stride_read.py) with an additional final path to the run 69 reports. Here old contains the run 69 packets and raw the run 83 packets.

```sh
python3 -B "$b/stride_read.py" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$work/verified83" "$dst" "$verify"
```

Use the same challenge, timing, transport, extraction and verification commands with arm=stride and name=stride. See [the format](../../../../specs/qwen3-hidden-stride.md), [the kit](stride.md) and [its manifest](../../results/qwen3-row-cost/run83/stride.sha256). The CUDA interval table uses the 192 affine6 rows of [the checked ladder scan](../../results/qwen3-packet/stride-bands.csv) sorted by label. Each row stores low, (high−low)/2, P−r·low, G−v·low, r and v. The Rust verifier regenerates them by integer arithmetic.

## Mixed product trees

For [run 85](../../../../research/observations/O0346-mixed-slabs.md) use a fresh directory and the same registered history set. Recompute the layout before staging. The command for joined also includes the stride control and the intermediate packed source. Its injected faults are compiled separately.

```sh
python3 -B "$b/slab_plan.py"
layers='center interval factored final box four cached projective hidden slack price gaps counts cover wide stride'
python3 -B "$b/stage.py" "$app" "$work/stride" $layers
python3 -B "$b/stage.py" "$app" "$work/packed" $layers packed
python3 -B "$b/stage.py" "$app" "$work/joined" $layers packed joined
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job85" joined
```

Use the same guarded lease, reader builds and collection with number=85. Point meta at the job source and dst at the results for that run. Use the same independent reader arguments as the previous comparison.

```sh
python3 -B "$b/slab_read.py" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$work/verified85" "$dst" "$verify"
```

Repeat the draw, pricing, timing and transport checks above. Use arm=packed and arm=joined separately with the same name as the arm in the kit instructions. See [the design](../../../../specs/qwen3-mixed-slabs.md) and the extracted guide for [packed](packed.md) and [joined](joined.md).

## Weighted rounds and matrix contraction

For [run 86](../../../../research/observations/O0347-weighted-terminal.md) repeat the matched preparation with fresh paths. The job for contracted includes joined, weighted and the separate injected build. The registration is the same public file as in the example.

```sh
python3 -B "$b/matrix_plan.py" "$inputs/device.reg"
python3 -B "$b/weighted_plan.py"
layers='center interval factored final box four cached projective hidden slack price gaps counts cover wide stride packed joined'
python3 -B "$b/stage.py" "$app" "$work/joined" $layers
python3 -B "$b/stage.py" "$app" "$work/weighted" $layers weighted
python3 -B "$b/stage.py" "$app" "$work/contracted" $layers weighted contracted
python3 -B "$b/job.py" "$app" "$work" "$inputs" "$work/job86" contracted
```

Use the same guarded lease and reader builds. Preserve all outputs on a driver failure. The historical driver expected every injected case to generate a packet. For this run it exited at the final assertion after saving the digests. Only injected case 50 changed the physical weight read before native proving. Its original [log](../../results/qwen3-row-cost/run86/contracted-fault50.log) reports zero bytes and status 34 in the model group. The collector checks this case separately. No other application of that allowance is supported. For number=86 set the job source, results and output paths as above.

```sh
python3 -B "$b/collect.py" "$work/job86" "$raw" "$dst"
python3 -B "$b/slab_read.py" "$work" "$meta" "$review" "$inputs" "$old" "$raw" "$work/verified86" "$dst" "$verify"
```

Repeat the instrumentation, cost, timing and transport checks. Use the [weighted](weighted.md) and [contracted](contracted.md) kit directions with the arm name as the kit label. The two designs are [weighted device](../../../../specs/qwen3-weighted-device.md) and [matrix terminal](../../../../specs/qwen3-matrix-terminal.md).
