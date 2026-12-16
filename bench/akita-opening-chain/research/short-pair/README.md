# Ordered 24-bit pairs

Use the [guarded norm inputs](../guarded-norm/README.md) and [rotary results](../rotary-rectangle/README.md). From this directory run

```sh
mkdir -p "$WORK" ../../results/short-pair
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC pair.cpp -o "$WORK/pair.dylib"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scan.py "$ROOT" "$WORK/pair.dylib"
```

[scan.py](scan.py) supplies 64 pairs per row to [the integer test](pair.cpp). Cross-check every state output maximum and tie count and each Q/K numerator maximum. Where the direct orientation succeeds the least valid y is used. A second valid y is exactly one step away. Test the marked formula on each missing orientation.

The plain option uses the direct order. Global chooses one orientation per 64. Basis allows the six bit functions, zero and their complements. Walsh includes all linear characters and their complements. Bank adds seeded random patterns and their complements. Use the first mask attaining the smallest miss count. Cheap minimizes the stated index and escape costs. Individual lists mandatory swaps. For m escapes per row use m+1 bits for the count, ceil(log₂ binom(64,m)) for the subset and 17m bits of payload. Use the same list convention without the payload for individual swaps. For an indexed pattern of rank j starting at zero charge 1+2 floor(log₂(j+1)) bits. No actual proof payload is emitted.

See [I0496](../../../../research/intents/I0496-short-pair.md) and [O0208](../../../../research/observations/O0208-short-pair.md).
