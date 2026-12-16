# Proving projected SwiGLU on supplied histories

Use the [Akita checkout, Rust and macOS tools](../sink-proof/README.md) and [Qwen3-0.6B export](../swiglu-quality/README.md) with the same Python environment. ROOT is the original checkpoint. WORK is the absolute scratch parent containing swiglu-quality/v16. Keep the Rust build and catalog scratch in a fresh subdirectory. Run the following from this directory. Run each timed sweep on its own.

```sh
set -e
unset AKITA_QA
here=$PWD
d="$WORK/swiglu-proof"
out="$here/../../results/swiglu-proof"
mkdir -p "$d/probe" "$d/replay" "$out"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_TARGET_DIR="$d/target"
for k in 20 21
do
  bash plan.sh "$AKITA" "$d/plans" "$k"
done
bash build.sh "$AKITA" "$d/build"
python3 -B challenge.py "$ROOT" "$d/probe"
cd "$d/replay"
bin="$CARGO_TARGET_DIR/release/swiglu-proof"
for k in 20 20e 21
do
  python3 -Bu "$here/trials.py" check "$bin" "$d/probe" "$d/plans" "$out" "$k"
done
for k in 21 20e
do
  nice -n16 python3 -Bu "$here/trials.py" time "$bin" "$WORK/swiglu-quality/v16" "$d/plans" "$out" "$k"
done
for k in 21 20e
do
  python3 -B "$here/compare.py" "$out" "$k"
done
```

## Statement

The public statement contains 28 fixed FFN weight triplets, scaling arrays, a pinned label table, the per-position normalized input H and rounded output Y for every layer. [trials.py](trials.py) pins the model registration from the adversarial fixtures, checks the real panel against the independent MLX export hashes, and derives the per-request pin before running either party. Both parties recompute the binding over the exact bytes. Endpoints contract the same public matrices. The relation does not connect H to a previous residual, certify attention, bind the whole network or prove a decoding decision.

The [v16 equations](../../../../research/intents/I0443-virtual-swiglu.md) fold the learned gains into Gate and Up weights. Check the diagonal input sphere and the registered per-neuron and Down bounds. The raw Q16 Gate selects a Q10 label after nearest rounding with ties up. Return zero below −16 and the positive linear tail above 16 with saturation at 32. Multiply by the unrounded Q20 Up, project through Q12 Down and round once by 2³². [data.rs](data.rs) prepares these signed quantities, splitting the wide Down products at 23 bits for exact accumulation. The public output must match. The [control](../../../../research/intents/I0444-activation-control.md) changes only the proof.

## Proof

The early signed Akita group holds the high remainder words. The activation mode adds three columns for the centered activation A−1. The two-pole product includes both remainder limbs and zero padding. A projected low limb supplies a separable claim on the Down map. In [project.rs](project.rs) the virtual method uses the projected Up and Down weights plus a fresh additive mask. The control uses unit weight and compresses the Gate and A pair. Both fix the model, boundaries, exceptions, range counts, scalar and early commitment before sampling the masks. Bind the late histogram before its comparison poles. Its signed column has eight limbs per key for virtual and two for activation. The [terminal claims](linear.rs) reduce to one joint Akita opening of both groups. The verifier runs as a separate process, consumes the packet and side file, and checks for unused transcript data.

The side file has 65,536 u32 counts, one i64 scalar and a sorted list of signed i32 exceptional addresses. Geometry 21 reserves 7/8 of 2²¹ slots for the dense center. Geometry 20e uses 7/16 of 2²⁰. The narrower exception reserve of geometry 20 fails on part of the real panel, so it is included only in the challenge tests. Capacity outside the observed panel needs a fallback. The challenge rows exercise signed extremes and clipped activations, with 137 live inputs. Both controls must accept the honest data and restored packet and reject every corrupted instance. The script overwrites only its scratch packet and side files.

## Measurements

Timings use independent processes with four Rayon threads and single-threaded BLAS. Warm seconds include witness preparation for the author. They exclude reading the public data, setup, and file I/O. Interval estimates use 30,000 paired bootstrap draws of complete requests with the ratio of means. Wall seconds and maximum resident set size include process startup. Setup, input, disk and warm columns need not sum to wall time. Aggregate table and packet sizes exclude the public boundary tensors and catalogs. Include the model, boundary data or their linking proofs in a complete comparison. Keep task-quality results separate from this arithmetic-matched control.
