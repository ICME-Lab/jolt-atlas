# An exceptional output and its signed interval

Use the [same v16 files](../ffn-gram/README.md) and keep the [Gram bounds](../../results/ffn-gram/weights.csv) in their sibling directory. Run here with NumPy and a compiler supporting signed 128-bit integers.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
t="$WORK/signed-gate"
o=../../results/signed-gate
m="$WORK/swiglu-quality/v16"
mkdir -p "$t" "$o"
python3 -Bu row.py "$m" "$o"
python3 -Bu certify.py "$m" "$o"
cc -std=c11 -Wall -Wextra -Werror -O3 -fPIC -shared direct.c -o "$t/direct.so"
python3 -Bu validate.py "$m" "$o" "$t/direct.so" > "$o/validate.log"
```

[row.py](row.py) takes continuous steps on the positive-part approximation to the gate product for both signs, then checks several rounded integer residuals with the original v16 normalization and a cap-free table. The saved residual has the largest absolute uncapped numerator in that search. The floating-point spectral values and fit trajectory are diagnostics only.

[certify.py](certify.py) fits separate multipliers per sign as in [I0458](../../../../research/intents/I0458-signed-gate.md). It splits the signed matrix products into integer limbs for binary64 GEMM under the 53-bit absolute accumulation bound. [validate.py](validate.py) reads the saved integer coefficients and the original weight bytes again. It checks the grid inequality, replays the residual with Python integers and uses [direct.c](direct.c) to sum every upper-triangular matrix entry directly in signed 128-bit arithmetic. The Python code then restores symmetry, sums squares in arbitrary precision and checks the floor roots, bounds and endpoint distances.

The [validation](../../results/signed-gate/validate.log) can be replayed without fitting or search. The upstream first-moment bound and radius are explicit premises. Floating-point differences in a fit are immaterial if the resulting integer pair passes the checks and gives the required envelope. See [O0178](../../../../research/observations/O0178-signed-gate.md) for limits.
