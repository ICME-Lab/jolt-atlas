# Projected value bounds

Use the original QWEN checkpoint from [raw-head](../raw-head/README.md), saved [Gram bounds](../gram-cap/README.md) and an absolute scratch directory WORK. Run here.

```sh
set -e
mkdir -p "$WORK"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
clang++ -std=c++17 -fPIC -shared -O3 cap.cpp -o "$WORK/cap.dylib"
python3 -B screen.py "$QWEN" "$WORK/cap.dylib"
```

[screen.py](screen.py) uses exact binary64 integer GEMMs under an absolute product-sum bound. [cap.cpp](cap.cpp) accumulates squares in unsigned 128 bits. It corrects the floating square-root estimate by integer comparisons. The division parameter is one throughout this scan. The direct grid uses an exact top digit alphabet shortened when needed. The margin uses a per-layer high-word check. The separate weak column is the earlier hypothetical weak-opening room.

See [I0479](../../../../research/intents/I0479-value-direction.md), [O0193](../../../../research/observations/O0193-value-direction.md) and the [Lean file](../../../../research/Akita/ValueDirection.lean). Build from research with `lake build` and inspect `#print axioms` for the five theorems.
