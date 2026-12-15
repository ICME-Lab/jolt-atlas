# Two points on one Q10 request

[The question](../../../../research/intents/I0218-two-point-request.md) extends [the scalar and fraction identities](../../../../research/Akita/TwoPoints.lean) to the same p1001 sources and a single Akita opening. Keep the two early sets of six shifts and both late slope/pole pairs. The 56-mark -twingt control forces a zero-net gap adjustment. The schedule keeps both I0215 entry reserves and assigns one field unit to each fixed independent pair. Every later obligation is charged separately.

## Build and replay

Start with the two standalone directories from [split-checks](../split-checks/README.md) as SPLIT. Use fresh absolute paths. The Metal and plain builds share no output binary. To verify archives without a device only prepare the check directory, build with the audit feature and copy the executable to BUILD/check/run. No inference source is needed for the read command. OUT must contain a copy of the two [public archive](../../results/two-point-request/public.tar.xz) and [manifest](../../results/two-point-request/public.csv) files. All other arguments in read mode may be unused paths. Start in this directory.

```sh
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 PYTHONDONTWRITEBYTECODE=1
ulimit -s 65520
python3 -B prepare.py "$SPLIT/check" "$BUILD/check"
( cd "$BUILD/check" && cargo +1.99.1 build --release --locked --features audit --bin akita-fold-check )
cp "$BUILD/check/target/release/akita-fold-check" "$BUILD/check/run"
python3 -B experiment.py "$ROOT" "$BUILD" "$PROFILES" "$CONTROL" "$TRIALS" "$OUT" read
```

For both builds use a fresh BUILD and the CV library and caches from split-checks. The full experiment regenerates each packet, verifies ordinary public bytes, checks all three streams against their plans, records application and typed Akita receipts, and replays the archive. Run from here.

```sh
sh build.sh "$SPLIT" "$BUILD" "$CV"
( cd "$BUILD/check" && cargo +1.99.1 test --locked --features audit --bin akita-fold-check -- --test-threads 2 )
python3 -B experiment.py "$ROOT" "$BUILD" "$PROFILES" "$CONTROL" "$TRIALS" "$OUT" all
```

[Direct bins](../direct-bins/README.md) reuses the build driver by passing a fourth argument for the preparation script. Independent schedules retain their own pins and transcript digests.

## Reading the results

The [work ledger](../../results/two-point-request/work.csv) gives application-only trial counts and actual proof bytes. The [rate calculations](../../results/two-point-request/rates.csv) add 18,944 expected Akita trials and the conditional codec allowance. Only rows matching the recorded suffix after the final hyphen correspond to that actual work level. Estimates for the other targets on a 120 case hold the prices fixed and vary the hypothetical guard. See [O0071](../../../../research/observations/O0071-two-point-request.md).

The [recorded times](../../results/two-point-request/compare.csv) include individual local traces. Later runs overlapped background builds. Use the 120 profile to locate the memory peak. The work sweep tests the transcript and byte costs. It cannot isolate throughput changes. The rate columns depend on the ideal transcript model and do not establish a security level for these binaries.
