# I0523 and I0525 — normalization over exact prefixes

## Window check on frozen updates

Use the ten archived inputs at TRACE from [the discrete radius replay](../discrete-radius/README.md) and a private scratch parent WORK. Use NumPy with assertions enabled.

```sh
set -e
d="$WORK/prefix-history"
r=../../results/prefix-history
mkdir -p "$d" "$r"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -dynamiclib stage.cpp -o "$d/stage.dylib"
python3 -Bu check.py "$TRACE" "$d" "$r"
```

[The row routine](stage.cpp) passes E=4295·2^(22+2p) to [the original ladder](../discrete-radius/radius.cpp), whose default stays at p=20. The first twelve integer fields are unchanged. The remaining fields give h, improvement J, fallback, U−S, selected width, selector bit cost, selector, selected digit, total window leaves and window bits above the two implicit low words. Set the selector to 0 for left, 1 for right and 2 for middle, trying in that order. One bit suffices when the public guard removes the middle. Use two otherwise.

[The independent check](check.py) recomputes all score slack bounds with arbitrary-precision integers from the original moments, compares the underlying stage digests and reconstructs the exceptional scores from raw inputs. The [counts](../../results/prefix-history/frozen.csv) use the full histories and h=8 or h=10. The pair control grants each slack the same minimal aligned bit width implied by the public upper bound on F. Counts exclude table, padding, correction and opening costs.

## Propagated updates on complete pairs

Use [the original panel](../swiglu-quality/README.md), the MLX environment and the [bounded-scale r20 control](../bounded-scale/README.md). Keep the exact same WORK parent and compiled library as above. Use the original checkpoint and test parquet required by the loader. The supplied sequences come from WORK/answer-proof/fixed.json. Run here with an empty case cache when changing an input.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -Bu quality.py "$QWEN" "$WIKITEXT_TEST" "$WORK/prefix-history" ../../results/prefix-history
```

[quality.py](quality.py) applies 16 procedures per item, resuming matching per-item scratch rows. Reuse the r20 attention, g26 phases, Q10 tied embedding, final gain and unmodified BF16 evaluation. Compare all old predictions and the BF16 digest to their earlier values. The first case includes independent signed matrix projections on the last row at the two boundary layers, a normalization check at each stage, and all later cases retain checks at stages 0,55,56. Every lower correction or window fallback has an independent audit. [Digests](../../results/prefix-history/digests.csv) record the effective registration or the narrow codes and column shifts. [Tables](../../results/prefix-history/tables.csv) contain the mass and SiLU control hashes.

[O0243](../../../../research/observations/O0243-prefix-history.md) defines each procedure. The [paired script](../norm-history/paired.py) uses the same draw indices for all arms, with seed 3570. Paired KL, target loss, top changes and correct counts use old r20 as reference. The bf columns compare with BF16. Count differences use percentage points of all targets. The absolute counts in items.csv and summary.csv are unscaled. Wide counts rows with k>16, skip_slots counts upper residual words, early_bits their actual unsigned widths and residual_leaves adds the implicit words. ff_rounds counts the per-site shifts before a possible proof transformation. A virtual raw Gate lookup can return its rounded label directly. product_wide counts local FFN inputs to Down outside signed 16 bits, with different units for the ordinary and virtual cases.
