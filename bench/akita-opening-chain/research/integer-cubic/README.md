# Integer Gate and Down experiment

Use the environment and stored inputs of [the real fit](../cubic-read/README.md). From this directory run

```sh
set -e
mkdir -p ../../results/integer-cubic
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
clang++ -O3 -Wall -Wextra -Werror -std=c++17 -fPIC -shared ../cubic-read/moments.cpp sums.cpp -o "$WORK/grid.dylib"
python3 -Bu screen.py "$WORK/swiglu-quality/v16" "$WORK/grid.dylib"
```

[screen.py](screen.py) reproduces the 32-request square fit from [O0201](../../../../research/observations/O0201-cubic-read.md) and checks every mask digest. See [I0490](../../../../research/intents/I0490-integer-cubic.md) for the registration equation. The digest in each output row covers the replacement Gate, Up, Down and A,B,C arrays in that order, as contiguous little-endian signed 64-bit words on the test machine. Coefficients are fitted in floating point. Use registered integers for deterministic inference.

The [native step](sums.cpp) splits each exact selected product into at most three limbs of at most 31 magnitude bits. Each Down sum on a limb has absolute summand mass below 2⁵² by the maximum absolute row sum. Integer-valued binary64 dot products are then exact. Rejoin them with signed 128-bit arithmetic. Retained products use a separate two-limb reconstruction. Across all original dots verify equality after rounding to the archived targets. For the first and last diagonal entry of every batch, check the projected inputs and independently evaluate the polynomial, selected dot and rounded results in Python integer arithmetic.

In [layers.csv](../../results/integer-cubic/layers.csv) the columns joint, cyclic, split and split_cyclic are sums of squared differences in code units against the archived outputs. These correspond to ordinary joint, modular joint, ordinary split and modular selected plus ordinary retained, respectively. The corresponding maxima and peaks are in code units. The [summary](../../results/integer-cubic/summary.csv) gives norm ratios and real maxima. The wrap columns compare modular with ordinary rounding. The changes column compares two ordinary roundings to one. maxbits counts weight magnitude bits only. [O0202](../../../../research/observations/O0202-integer-cubic.md) gives the interpretation and limits.
