# I0503 — an ordered projection for the virtual V/O quotient

Use the [Q12 frozen-layer setup](../virtual-value/README.md) including the original p1001 inputs, raw BF16 snapshot and integer head schedule. Run here with absolute input paths, shared libraries built as in that setup, WORK pointing to a fresh writable directory and the same NumPy environment.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK" ../../results/ordered-filter
clang++ -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror scan.cpp -o "$WORK/scan.dylib"
python3 -Bu scan.py "$ROOT" "$QWEN" "$WORK/cap.dylib" "$WORK/mass.dylib" "$WORK/scan.dylib"
```

The driver loads the definitions before the outer loop in [the V/O test](../virtual-value/measure.py). It repeats only the full Q12 arm with 16 or 17 mass bits. Integer maxima and registration caps are cross-checked layer by layer. The residual input of each layer is held fixed at the old Q10 value. The next state's low words are freshly computed for this isolated attention update. Check coverage and report high violations before relying on the layout for an inference procedure.

Each application row contains m contiguous signed lows. One sign and w distinct shifts in a dyadic domain of b buckets are drawn by mt19937_64 from the listed seed. Rejection of repeated shifts leaves a uniform fixed-size subset in the ideal independent-bit experiment. This generator serves only a reproducible measurement. Compute an integer sum into each output lane, then compare every magnitude with the worst legal K across all layers. The 32-bit wire convention includes empty buckets. Early counts apply to additional projector source entries only. All inputs, scale and remainder checks, the range on each reply, verifier projection, extension evaluations and Akita commitments would still have to be supplied.

See [I0503](../../../../research/intents/I0503-ordered-filter.md), [Lean](../../../../research/Akita/OrderedFilter.lean) and [axioms](../../results/ordered-filter/axioms.log).
