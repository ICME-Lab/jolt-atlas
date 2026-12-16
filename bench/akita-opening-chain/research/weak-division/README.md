# Screening Akita roots for integer division

Use the pinned Rust checkout and the plans created by the [SwiGLU proof study](../swiglu-proof/README.md). AKITA and WORK are absolute paths as in that study. Run here with Python 3 and a fresh scratch directory.

```sh
set -e
d="$WORK/weak-division"
mkdir -p "$d"
bash build.sh "$AKITA" "$d/build" "$WORK/swiglu-proof/plans" > "$d/actual"
python3 -B screen.py "$d/actual"
```

The Rust program reads validated schedules and reports the alphabet diameter before and after source recomposition. The script checks the stored parameters, searches below, above and by stride and checks the two parity examples. For a CPU-only arithmetic replay pass the saved [profiles](../../results/weak-division/profiles.csv) as input. The script reads the entire file before replacing it. [I0468](../../../../research/intents/I0468-weak-division.md) specifies which hypotheses the lift requires. Rebuild its [Lean module](../../../../research/Akita/WeakDivision.lean) in research with `lake build` and run `#print axioms` on the eight named theorems to reproduce the separate audit.
