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
