# Shared head cells

Use the [raw head environment and data](../raw-head/README.md), including the saved bounds, the Q10 p1001 trace under ROOT and the original checkpoint at QWEN. With an absolute scratch directory WORK, run here.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK"
python3 -B cells.py
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC scan.cpp -o "$WORK/scan.dylib"
python3 -B scan.py "$ROOT" "$QWEN" "$WORK/scan.dylib"
```

The [table script](cells.py) uses trial division below 2³² and integer square midpoints. The [scan](scan.py) uses exact binary64 integer GEMMs under checked bounds for the quantized raw projections. The [integer kernel](scan.cpp) starts from a floating estimate and corrects both sides of each square-root inequality. The common-mass search also uses a floating starting point and finishes with exact adjacent integer comparisons. It checks every row total. One row per head receives an independent Python check of all five unrounded-projection rules. The audit build adds `-fsanitize=undefined -fno-sanitize-recover=undefined`. The reference, probabilities and error metrics are floating-point quantities.

For shaped12 use Q12 projection weights and the original g26 projection round, squared norm, shaped divisor and rotation. Shaped uses the same rule on the mixed projection scales. The other treatments retain raw integer products until the final channel round. In the [coordinate records](../../results/head-cells/coordinates.csv), local errors and changed counts use the mixed ideal projection and its nearest integer respectively. For the two diagnostic rows gain_phase and weight use only the main sse and peak columns.

See [I0476](../../../../research/intents/I0476-head-cells.md) and [O0190](../../../../research/observations/O0190-head-cells.md). From research run `lake build` and inspect `#print axioms` for each named theorem in [HeadCells](../../../../research/Akita/HeadCells.lean).
