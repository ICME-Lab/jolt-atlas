# Split-check experiments on a complete Q10 request

[I0210](../../../../research/intents/I0210-split-checks.md) tests the p1001 schedule with w high windows per attention block or residual tree and g separate multiplicity columns in the last lookup. Only the two changed catalog groups vary. The three model, digit and attention producers and the slot producer are fixed. See the [layout estimates](../../results/split-checks/layouts.csv), [ordered groups](../../results/split-checks/catalog-groups.csv) and [setup capacities](../../results/split-checks/capacity.csv).

The plain audit reader expects the chosen layout, full vocabulary, shared basis, reduced internal tree edges and joint work level. All three binary challenge plans and the work target enter the digest in each part. The profile is trusted local input. The base w1g1 reader can replay the original guarded proof byte for byte.

## Reproduce

Use disposable directories outside the workspace and the standalone Rust 1.99.1 build in [guard-budget](../guard-budget/README.md). Start with a recording check project and an ordinary Metal gpu project after apply.py in BASE. ROOT holds the Q10 weights and prompts described in [causal](../causal/README.md). CONTROL holds the 13 public files of the original joint-120 p1001 proof. CV has the plain and gpu target caches and the Metal resident library. Use absolute paths. Run in this directory with Python supporting the original inference driver.

The [catalog archive](../../results/split-checks/catalogs.tar.xz) contains only the eleven public schedule artifacts in [the manifest](../../results/split-checks/catalogs.csv). To regenerate them independently, build [layouts.rs](../causal/layouts.rs) against the same six Akita dependencies and run its split-checks command alongside window-prefix-20.akita. Compare w1g1 with the original before running the stock inspect and capacities subcommands. Run `python3 -B catalogs.py "$PROFILES" "$RESULTS"` with those reports named catalog-groups.csv and capacity.csv and the planner summary named layouts.csv.

```sh
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 PYTHONDONTWRITEBYTECODE=1
ulimit -s 65520
mkdir -p "$BUILD" "$PROFILES"
tar -xJf ../../results/split-checks/catalogs.tar.xz -C "$PROFILES"
for side in check gpu
do
  python3 -B prepare.py "$BASE/$side" "$PROFILES" "$BUILD/$side"
done
( cd "$BUILD/check" && CARGO_TARGET_DIR="$CV/plain/target" cargo +1.99.1 build --locked --release --features audit --bin akita-fold-check )
cp "$CV/plain/target/release/akita-fold-check" "$BUILD/check/run"
( cd "$BUILD/gpu" && CARGO_TARGET_DIR="$CV/gpu/target" cargo +1.99.1 rustc --locked --release --features metal --bin akita-fold-check -- -L "native=$CV/gpu" -l static=resident -l framework=Foundation -l framework=Metal -l dylib=c++ -l dylib=objc )
cp "$CV/gpu/target/release/akita-fold-check" "$BUILD/gpu/run"
python3 -B run.py "$ROOT" "$BUILD" "$PROFILES" "$CONTROL" "$TRIALS"
python3 -B audit.py "$BUILD" "$TRIALS" "$OUT"
```

For public replay only, build the check side, copy public.csv and public.tar.xz to OUT and run `python3 -B audit.py "$BUILD" "$TRIALS" "$OUT" read`. TRIALS need not exist for this mode. The audit checks each digest, restores exactly 13 files per case, replays the original public reader and checks the point, value and group order across the six groups. The private model weights, Metal backend and inference trace are unnecessary for replay.

## Interpret the profiles

- Bare w and g use the [guard-budget](../guard-budget/README.md) reserves. The -a control uses the affine and counter bounds. The -c case uses the short counter tensor. The -t case also switches four tag sites to short tensors.
- The -dt case prices the remaining scalar calls with [I0215](../../../../research/intents/I0215-round-prices.md). Its two entry reserves stay at 32 in the recorded protocol. [I0219](../../../../research/intents/I0219-entry-prices.md) analyzes them separately.
- The -gt case uses the extra sparse-gap draw on a producer control with zero net changes. It retains the older fallback costs. Treat this control separately from the ordinary requests.
- The two malformed producers exchange one count at two different keys across windows or slopes. Each panel total and the summed histogram survive. Increasing a work target changes the bound transcript and the observed nonce search.
- Application costs count the first successful nonce inclusively and keep expected trials distinct. The [accounting](audit.py) adds Akita field and fold work separately. Every conditional rate still requires an authenticated fixed candidate, correct transitions, uniform challenges and an oracle model. A local target is not a request security estimate.
