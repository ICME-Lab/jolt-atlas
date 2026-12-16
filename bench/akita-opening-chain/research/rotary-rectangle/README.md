# Two Q10 roundings under loose bounds

Use the ten archived inputs in the [guarded norm setup](../guarded-norm/README.md), the [attention data](../../results/attention/quotient.csv) and a scratch directory WORK. From this directory run

```sh
mkdir -p "$WORK" ../../results/rotary-rectangle
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC ../short-rectangle/filters.cpp -o "$WORK/filters.dylib"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scan.py "$ROOT" "$WORK/filters.dylib"
```

[scan.py](scan.py) uses the original scale and phases, virtual lows, the centered square of residues modulo 16 and the triangular mask. It repeats the [short filter](../short-rectangle/README.md) with public seeds derived from the case, stage, mode and group. A base field evaluation is a test of the calculation. It is separate from the ideal challenge experiment of [I0491](../../../../research/intents/I0491-short-rectangle.md).

In prices.csv the diagnostic columns through loose_bytes use K=31473663. failed and loose_saved include the intermediate Y. fallback and loose_bytes exclude Y, as do wide_failed and all proposed costs for K=1024·65535. wide_terms counts shifts added into signed accumulators. The fixed_h scenario groups two arbitrary bytes. The compact count groups by known gain width within each layer. A public rotation class uses b bits per pair, with floor(16/b) pairs per occurrence within the layer. Omit b=0. The retained scalar terms are the 24 full remainder lows, 32 mean slacks and the original 8T² gap shape. Only old_padded changes T to the next power of two. Logical counts do not allocate trees or include the table and root profiles. See [O0205](../../../../research/observations/O0205-rotary-rectangle.md) and [the Lean module](../../../../research/Akita/RotaryRectangle.lean).
