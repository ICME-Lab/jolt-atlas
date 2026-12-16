# I0514 — shifted feedback and an exact packed word

Use the [coordinate clock inputs](../pair-clock/README.md) and completed integer results. Use NumPy and a C++17 compiler. Set WORK to a writable scratch directory.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK" ../../results/packed-feedback
clang++ -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror scan.cpp -o "$WORK/feedback.dylib"
python3 -Bu scan.py "$WORK/feedback.dylib"
```

[The driver](scan.py) reproduces the previous dyadic, 31+17 and 25+23 nearest disagreement counts and query and write RMS for every clock, pattern and gain. The 31tie and 25tie rules place the first bias at the maximum low residue. The 25align rule uses the known query residue. The 31exact and 25exact rules use independent scalar rounding on the original dyadic divisors. The 25stride case uses the full rectangular alphabet and its own divisor. The independent rules check both the nonlinear packed label and the structured shortcut in [the integer kernel](scan.cpp).

For coupled arms missed_ties counts nearest-innovation differences exactly on the tie. Residue change counts departures of the pre-write query from divisibility by b. For independent packed arms t_nonzero counts nonzero *high* query remainders. Overlap counts sites where the preceding high interval also covers the first remainder. Dyadic counts differences in active innovations across full trajectories. At a zero gate the wide and short encodings need not have the same raw code. Neither changes the state.

The [stride screen](../../results/packed-feedback/grid.csv) covers g=1,…,256 with k=2g. For an exact divisor Bk and a trial S, take the nearest integer C to B(Sk−1)/511. By F1750 and F1751 the exact rescaling exists if the absolute length difference is below S. Larger S than floor(512/k) are impossible since S(Bk−1)<512B and k≥2. A missing solution has scale zero. Positive scales in the grid identify the first solution and a valid shift. The measured fixed-support arm always uses the simple upward stride without rescaling.
