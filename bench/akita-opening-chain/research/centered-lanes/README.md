# I0516 — centered full-value responses

Use the same ten histories and toolchain as [the previous projections](../block-filter/README.md). Set TRACE to the original trace root and WORK to a scratch directory.

```sh
set -e
mkdir -p "$WORK" ../../results/centered-lanes
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared scan.cpp -o "$WORK/centered.dylib"
python3 -Bu scan.py "$TRACE" "$WORK/centered.dylib"
```

The [driver](scan.py) recomputes X, the original Q10 Y, both canonical high directories and the original low energy. Full includes all positions. After puts zeros at the [initial run](../prefix-energy/README.md) without moving later positions. X uses only the residual, XY also includes the normalized outputs. Use either contiguous channel lanes or time lanes padded to a multiple of m separately on each channel. For the latter verify every lane energy against the complete row energies. The support file reports one time vector at each occupied channel with alignment 128, independently of other choices of m.

The [kernel](scan.cpp) draws a row sign and a binary support from the same deterministic seeds as before. Compute ordinary and centered responses on the same draws. Use the signed total left by the first bucket sweep for centering, with the parity of the unsigned energy. Independently check the two projections by weighted transposes in the field. The code tests the scalar identities. It does not authenticate them. The count of subset additions excludes transposes, centering and digest checks.

For [the two ideal upper bounds](../../../../research/intents/I0516-centered-lanes.md) report the base-two logarithm capped above at zero, evaluated in binary64 by subtracting the largest exponent first. These are model-based honest tails for the fixed inputs. The channel count, peak answer, and number passing come from the supplied deterministic draws.
