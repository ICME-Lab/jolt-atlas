# Virtual V on frozen histories

Use the Q10 trace ROOT and BF16 QWEN snapshot from [raw-head](../raw-head/README.md), [head radii](../gram-cap/README.md), [lattice code](../norm-lattice/README.md) and [pair encoder](../guarded-pair/README.md). Set WORK to an absolute scratch directory. Run here.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK"
clang++ -std=c++17 -O3 -shared -fPIC ../value-direction/cap.cpp -o "$WORK/cap.dylib"
clang++ -std=c++17 -O3 -shared -fPIC mass.cpp -o "$WORK/mass.dylib"
python3 -B tables.py
python3 -B measure.py "$ROOT" "$QWEN" "$WORK/cap.dylib" "$WORK/mass.dylib"
```

[measure.py](measure.py) quantizes V at scale wv and O at wo. The split arm first rounds V at 128u, prime and prime4 use the two listed multipliers over 65437, and the others leave V virtual. Columns of V and the matching O segments are checked by [the directional bound](../value-direction/README.md) including exact divisibility by d. The registration range_words column is the ordinary independent digit ceiling before sharing. The summary columns sse, value, mass, magnitude and split are RMS quantities after pooling the corresponding sums of squares in quality.csv.

Integer dot products use checked binary64 bounds. For the nonnegative attention mass matrix the exact row sum bounds every partial absolute product. The final dot splits the integer left operand into high and centered low pieces at 24 bits before checked reconstruction. [mass.cpp](mass.cpp) corrects a floating starting estimate to the exact adjacent integer comparisons. [tables.py](tables.py) checks each integer exponent column with its predecessor, including the sentinel. The slack column uses the conservative bound n+floor(R/1911). Numerical references and grid selection for the model weights are floating-point.

Read [I0481](../../../../research/intents/I0481-virtual-value.md), [O0195](../../../../research/observations/O0195-virtual-value.md) and the [Lean proofs](../../../../research/Akita/VirtualValue.lean). Use `lake build` and `#print axioms` in research.
