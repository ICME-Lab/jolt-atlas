# I0532–I0534 on complete Qwen3-0.6B histories

From this directory use the same checkout, MLX environment, pinned original QWEN directory, WIKITEXT_TEST and scratch parent WORK as [the exact-prefix replay](../prefix-history/README.md). Keep the original answer-proof/fixed.json, prefix-history results and source controls. Use a fresh scratch subdirectory if changing the model, backend, dependencies or inputs.

```sh
set -e
d="$WORK/level-history"
r=../../results/level-history
mkdir -p "$d" "$r"
sed 's/14<=p/12<=p/' ../prefix-history/stage.cpp > "$d/stage.cpp"
clang++ -std=c++17 -Wall -Wextra -Werror -O3 -dynamiclib -fPIC -fsanitize=undefined -fsanitize-trap=undefined -I../prefix-history "$d/stage.cpp" -o "$d/stage.dylib"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu quality.py "$QWEN" "$WIKITEXT_TEST" "$d" "$r"
python3 -B contrasts.py "$r"
```

[The driver](quality.py) extends the normalization input guard down to mass exponent 12. The compiled row routine checks the same divisor, score window and lifts as before. The raw activation table at each exponent uses NumPy binary64 and floor after adding 0.5. Its [hashes](../../results/level-history/tables.csv) define the measured labels. The [registered data](../../results/level-history/digests.csv) use b=0 for source float32 arrays. A signed low digit belongs to [−4,4). The two boundary layers of item zero also check last-row projections, including independent reconstruction of all virtual attention levels. Every case checks the lower corrections and any fallback. Results resume from stamped per-item prefixes in the scratch directory.

[O0248](../../../../research/observations/O0248-level-history.md) defines the variants. The old rows in items.csv are imported for [paired resampling](../norm-history/paired.py) and excluded from summary.csv. Use that script's bf_nll fields for differences against BF16. Other differences use old r20. The supplementary [contrast script](contrasts.py) uses the same seed and whole-item draws. It subtracts the second named rule from the first and counts strictly smaller item means. No data-dependent filtering is applied to the histories.
