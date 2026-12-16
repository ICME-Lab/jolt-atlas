# I0501 — replay complete supplied histories under a row-dependent normalizer

Use the [64 frozen BF16 histories and MLX environment](../swiglu-quality/README.md) and the [fixed-mass attention model](../common-quality/README.md). TEST is the local WikiText test parquet required by the common loader. WORK is the absolute parent of the sibling scratch directories. Run from here with the original local checkpoint at ROOT.

```sh
d="$WORK/norm-history"
r=../../results/norm-history
mkdir -p "$d" "$r"
clang++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror norm.cpp -o "$d/norm.dylib"
python3 -Bu scan.py "$ROOT" "$TEST" "$d" "$r"
python3 -Bu paired.py "$r"
```

Keep the attention family, embeddings, FFN, gates and readout unchanged within each comparison. The control uses the original 14 or 16 reciprocal bits. Large uses the prime and integer root of [I0470](../../../../research/intents/I0470-guarded-norm.md). Each small-prime variant uses Q10 gains, u=32, integer squared comparisons around a floating-point seed and the exact output bias. Dense and naf always separate the high correction. The plain variants never separate it. Switch variants select by certified input energy. On the first request independently check the largest-energy input row of every stage with Python integers and all original controls against the unmodified hidden normalizer.

The scoring convention matches [the earlier panel](../swiglu-quality/panel.py), including the full-vocabulary reference direction for KL. Compare the BF16 prediction hashes and the g26 control hashes and maxima. The Q10 gap is before the original key shift. For g26 it is the unscaled difference to the row maximum. For r20 it includes the additional mass shift. Address failures refer to 17-bit direct gaps only. The full hidden and final normalizations run even on prompt positions. Only the required predictions contribute to the token metrics.

Stats include maximum row energy, a high-only upper bound Σ(65536|H|+32768)², low-word energy, component magnitudes, absolute high parts and adjacent X high differences. The previous high before the first stage is zero. A breach means magnitude above 127. The empirical row error uses double precision relative to the exact-real formula at that row's own X and integer gain. Its peak is rounded upward to millionths for reporting. The analytic guarantee uses [the energy argument](../../../../research/intents/I0501-norm-history.md). The code does not run a prover.

For [paired contrasts](../../results/norm-history/paired.csv) take the difference to old within each family. The bf-prefixed columns use BF16 as the control. NLL and KL are in nats per target, other contrasts in percentage points of all targets, including strong_changed. Draw 30000 bootstrap samples of 64 complete requests with replacement using NumPy seed 3570. For each replicate recompute both the sum and the target count. The 2.5 and 97.5 percentiles describe sensitivity to the selected histories. These intervals are pointwise and the panel is exploratory.
