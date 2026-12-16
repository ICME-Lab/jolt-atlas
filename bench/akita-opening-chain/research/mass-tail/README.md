# I0502 — zero labels and integer slack on the r20 fixture

Use the [r20 archive](../common-quality/README.md) with the three arrays and mask matching the [saved digests](../../results/common-quality/fixtures.csv). Supply WORK as the absolute scratch parent. From this directory run

```sh
d="$WORK/mass-tail"
mkdir -p "$d" ../../results/mass-tail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
clang++ -std=c++17 -O3 -shared -fPIC scan.cpp -o "$d/scan.dylib"
python3 -Bu scan.py "$WORK/common-quality/r20" "$d/scan.dylib"
```

Compute each signed dot exactly in binary64 under the absolute partial sum bound. Reconstruct the least shift by integer search and verify the current and predecessor inequalities on every row. The both policy uses 27833. Lower uses 27832 if removing the entire zero-current part from the predecessor still gives strict excess.

The dyadic layout first decomposes each live prefix into its maximal aligned dyadic blocks. Recurse from the top, charging one decision bit at size two and above. Runs take the longest passing group from the current site, otherwise keep the site explicit. Extending a failed group cannot make it pass since a successful center restricts to every subgroup. Charge one bit per single or eleven per run with length minus one. A center adds 18 bits per successful block. Each included block checks its first positive margin against the direct sum. Compare slacks at both centers. The fields free_one, with_slack and fixed_two respectively charge one, one or two as needed, and two logical reads per group. Map and center bytes omit any width selection, hidden digits, row guard selection, registration and opening work. See [O0212](../../../../research/observations/O0212-mass-tail.md).
