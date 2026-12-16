# Disjoint slots on X and Y

Use the [short rectangle setup](../short-rectangle/README.md) and ROOT with all ten archived Q10 requests. Use Python with NumPy. From this directory run

```sh
set -e
mkdir -p "$WORK" ../../results/block-filter
clang++ -std=c++17 -shared -fPIC -O3 -Wall -Wextra -Werror scan.cpp -o "$WORK/scan.dylib"
python3 -Bu scan.py "$ROOT" "$WORK/scan.dylib"
```

Reconstruct all 57 pre-normalization and normalized planes. Match their low energies, positions and high counts to [the prior scan](../../results/short-rectangle/coefficients.csv). Concatenate both families with lanes contiguous inside a row. The digest seed is the low-endian integer in the first eight SHA-256 bytes of BlockFilter/case/m. Use the reproducible MT19937-64 stream for an independent sign bit and two 64-bit support words per row, then the scalar projection vectors reduced modulo P=2⁶⁴−59. These are check data. The [mathematical bound](../../../../research/intents/I0504-block-filter.md) assumes independent uniform symbols and field vectors.

For each number of chunks use balanced sizes and cap the integer buckets at 16 MiB, excluding labels and auxiliary vectors. Minimize the charged additions in the first direction. The transpose counts one add per label per row and one per nonzero label in the precomputed tables. The C++ code computes that side of the projection from the original data. Python checks the public response on the same vectors with integer arithmetic. Every signed vector accumulation fits since an individual channel is bounded by 32768 times the number of rows. The signed 128-bit inner products on the original inputs sum at most 1024 values of magnitude below 2⁷⁹. The unsigned modular accumulation uses reduced factors.

The [arithmetic totals](../../results/block-filter/projections.csv) include four-byte responses, plus the conditional three-byte budget under the stricter symmetric limit 2²³−1. A failed test requires a fallback. Neither layout includes framing, high directories, other claims or their verification. Mask bits count ideal randomness including signs. No claim about elapsed time or complete security follows.
