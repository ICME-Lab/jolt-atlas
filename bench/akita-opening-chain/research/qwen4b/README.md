# Larger Qwen text decoders

Use the complete pinned language decoder, normalization and tied embedding caches described in the [transfer study](../qwen35-transfer/README.md). In particular, finish the two decoder downloads and digest checks used in [O0337](../../../../research/observations/O0337-tied-quality.md). Keep their temporary working directory as `work`. No model data is committed here. Commands start in the checkout root.

## Static envelopes

```sh
base=bench/akita-opening-chain/research/qwen4b
export VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python3 -B "$base/single.py" "$work"
```

[The sweep](single.py) reads the same byte ranges as the reference decoders and uses NumPy with assertions. Each row sum of squares is exact in FP64 by the operand bound. Use Python integer square roots for the Cauchy bounds. In the last projection use nonnegative chunks whose sums each have fewer than 2⁵³ units and restore their powers of two with Python integers. Cross-check the first row, middle row and maximum row with direct integer sums. Indices start at zero. The `fine8` line uses the full pair at Q40. The three coarser variants change only the bound on the label, with a corresponding prefix shift. The `no_lift` column tests a more conservative reserve of 2⁶⁰ units. See [O0349](../../../../research/observations/O0349-fine-prefix.md).

## Paired FFN trajectories

Use the [O0337 cache](../qwen35-transfer/README.md), including both sets of eight input files, the reference scores and all tensor ranges. Supply the once24 device registration as `reg`, using the pinned digest in the script. Only the registered SiLU runs are read from it. Use the MLX and NumPy versions from [the reference](../../results/qwen35-transfer/inputs4-code.csv) on macOS with clang++.

```sh
home="$work/single-ffn"
mkdir -p "$home"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -dynamiclib "$base/directions.cpp" -o "$home/dir.dylib"
for tag in 4 08
do
  python3 -B "$base/trajectory.py" "$work" "$home" "$reg" "$tag"
  python3 -B "$base/score.py" "$work" "$home" "$tag"
done
```

[The replay](trajectory.py) validates hashes for the original code, weights, input IDs, final reference and Q5 and Q8 Gate arrays. For integer projections bound absolute partial sums strictly below 2⁵³ before FP64 multiplication. Split a Down input if necessary. Independently recompute selected Gate and Down outputs with integer arithmetic. [The direction check](directions.cpp) uses a floating estimate only to initialize an exact integer bracket. It tests the previous divisor on its own rounded vector. The `moves` field counts rows where the current vector would fail to witness the predecessor. The `stride` field counts divisors above 2³². [The output comparison](score.py) checks the earlier full-vocabulary reference and sampled direct integer products. Compressed [4B](../../results/qwen4b/positions4.csv.xz) and [0.8B](../../results/qwen4b/positions08.csv.xz) CSVs use target positions 1 to 1023. See [O0350](../../../../research/observations/O0350-ffn-transfer.md).

## Full 4B attention

Use the same environment and paths after generating the [bounds](single.py). Keep `dir.dylib` from the preceding commands.

```sh
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -dynamiclib "$base/attention.cpp" -o "$home/attention.dylib"
python3 -B "$base/integer.py" "$work" "$home" "$reg" 4
python3 -B "$base/score.py" "$work" "$home" 4 full g26
```

[The integer decoder](integer.py) constructs the 4B rotary and mass tables and records their digests, projection bounds, direction bands, all shifted gap and Gate tail supports. [The exact crossing](attention.cpp) discards only terms already below the first zero weight, which stay zero at every nonnegative shift. It checks both sides of the crossing. The previous negative shift is handled by a mass above the budget at a maximum. Each group is also sampled by a separate implementation starting from the full prefix. See [O0351](../../../../research/observations/O0351-integer-four.md).
