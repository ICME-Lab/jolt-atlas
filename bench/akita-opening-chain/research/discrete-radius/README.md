# I0521 — normalized skips and exact prefixes

Use the same ten saved inputs and local Python environment as [the lane measurements](../centered-normalization/README.md). TRACE contains p54, p216, p1024, pmax, p1001 and pnext. WORK is a scratch directory.

```sh
set -e
mkdir -p "$WORK/discrete-radius" ../../results/discrete-radius
lib="$WORK/discrete-radius/radius.dylib"
clang++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -dynamiclib radius.cpp -o "$lib"
python3 -Bu frozen.py "$TRACE" "$lib"
```

The [kernel](radius.cpp) takes 1024 signed numerators in units of 2⁻³² of one Q10 count. It assumes the tested domain, including total augmented energy below 2¹¹⁶ and radius between 8192 and 131072. A binary64 root supplies a starting point only. Exact signed 128-bit comparisons correct it in either direction. Keep assertions enabled. The return is a signed i32 code per coordinate and twelve signed i64 fields per row, in order d, predecessor, k, stride C, exact-energy divisor, S, M, second candidate used, changed lower sites, absolute correction sum, number of signed high sites and peak code magnitude.

Let B=65536. Include B, then for 1≤k≤32 set m=2ᵏ. Keep d=B+(m−1)C for integer C from 1 through B when mB/2+(m−1)≤d≤mB. The first value in a band has predecessor mB/2. Every other value has predecessor d−m+1. Set t to the least positive integer with t²(R²+256)≥‖X‖²+E and snap it up to the ladder. If the [discrete score](../../../../research/intents/I0521-discrete-radius.md) is positive, take the next value. Check the bracket, true winning score and the strict lower score, trying the same H before computing the predecessor's nearest code. The selected d can be smaller than the first one meeting d²R²≥‖X‖²+E.

[Replay](frozen.py) uses every update in the historical order. It checks the direct residual decomposition 0≤h<m, 0≤r−Ch<B with h=min(m−1,⌊r/C⌋) on every Python audit row. This is a deterministic selection among equivalent encodings. The stage digests concatenate the raw little-endian code matrix followed by the integer fields after each stage. The first small controls precede the history runs. The checks column counts history audits only. The state error compares the incoming carried state to the historic state in Q10 counts, averaged first over channels. The maximum over rows of that channel RMS appears as state_peak. Direction errors compare unit-scaled vectors by Euclidean length. Tensors and large integers are never reconstructed from rounded reporting columns.
