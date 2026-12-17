# I0565 — one native opening for the public readout

Use the [complete fixed replay](../connected-claim/README.md) and retain all its scratch rows. Use the signed model and the [pinned Akita checkout](../sink-proof/README.md) at b2a2506e0f3b4f86321106d253c4a8521c434e99. Run from this directory on Apple silicon with Accelerate, NumPy and Rust 1.99.1. Use fresh scratch and output paths. Leave the sibling results available for independent checks.

```sh
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
base=$PWD
d=$WORK/vocabulary-proof
out=$base/../../results/vocabulary-proof
mkdir -p "$out" "$d"
export CARGO_TARGET_DIR="$d/target"
bash build.sh "$AKITA" "$d/build"
exe="$CARGO_TARGET_DIR/release/vocabulary-proof"
python3 -Bu prepare.py "$QWEN" "$WORK/connected-claim" "$d" "$out"
(cd "$d" && "$exe" plan >catpin 2>plan.log && /usr/bin/time -l "$exe" register "$(cat catpin)" >registered 2>reg.log)
for op in controls rotation panel; do
  python3 -Bu trials.py "$exe" "$d" "$out" "$op"
done
python3 -B summary.py "$out"
```

Use a clean results directory for new runs. [trials.py](trials.py) resumes rotation and panel rows keyed by request, mode and trial. [summary.py](summary.py) requires complete coverage and repeated packet identity. Controls mutate each frame, truncate and append, change the public source and registration and try newly produced inconsistent witnesses. [policy.py](policy.py) replays the binary64 prefix rule after native acceptance. Keep assertions enabled. A reader has the expected catalog and registration pins, public model metadata and exact request. Its working directory has no private inputs. It runs under the same account as the author. This tests input independence, without operating-system access isolation.

[prepare.py](prepare.py) checks the original sampled trace, the W, gain and radius digests and all leader and proposal records. The model pin binds the ordered integer matrix commitment and public metadata. Each item has a 12-byte header, four bytes per token including the prompt and 4096 bytes of signed H per target. Proposals contain IDs and caps. Warm timing starts after static setup, loading the public input, recomputing the group commitment and reading the proposed lists. It includes the registration check, projection and exception rescoring, packing, both reductions, CPU Akita proof or verification. File I/O for the packet and public policy replay are separate. Wall and process peak include cold work. The reader gets all seven length-framed components. Wire includes 28 bytes of framing. The separately furnished request and registered data are outside wire.

The direct controls use scales 786432 and 524288 (matched). Dyadic, exact32, affine32 and exact16 use 524288. An exact repair uses a full offset. Only affine32 permits a nonunit slope. Live counts low words. Padded counts also charge the forced zeros in the product tree. High words and all changes are in the mask frame. No timing for finding the proposal, deriving H or evaluating the original transformer is implied. For proof equations and scope see [I0565](../../../../research/intents/I0565-vocabulary-proof.md) and [O0266](../../../../research/observations/O0266-vocabulary-proof.md).
