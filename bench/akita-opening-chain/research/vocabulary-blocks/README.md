# I0563 — aligned triangular tests

Run [the complete policy replay](../connected-claim/README.md) first. Keep its array cache and model. Use the same macOS MLX environment. Use a new scratch directory after changing data.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK/vocabulary-blocks" ../../results/vocabulary-blocks
clang++ -O3 -Wall -Wextra -Werror -std=c++17 -dynamiclib -fPIC -o "$WORK/vocabulary-blocks/scan.dylib" scan.cpp
python3 -Bu screen.py "$QWEN" "$WORK/connected-claim" "$WORK/vocabulary-blocks" ../../results/vocabulary-blocks
```

[screen.py](screen.py) checks the tied registration, signed bounds, exact leaders and every original raw projection using the replay kernel. It constructs q by rounding y/s half up and e by rounding the distance up in units of s. Scales are (2+k)·131072 for k=0 through 6. The norm product bounds the sum of absolute products below 2²² for auxiliary queries. The binary32 matrix products are exact under these bounds. Two entries per row and scale are cross-checked in integer arithmetic.

[scan.cpp](scan.cpp) uses the uniform slightly stricter threshold on the full rectangle. Choose c by rounding the mean residual half up, clipped to [0,65535]. A block passes when twice the sum of triangular numbers is at most c(c+3). With the same center at every depth a passing node covers all descendants. If P(n) aligned size-n nodes pass, P(n)−2P(2n) of them are maximal, with P(256)=0. Count one bit per visited node down to size four, two words per passing terminal and one per direct site. A fixed size n instead costs pairs−(n−2)P(n) words excluding other terms.

- full, rank and cap refer to the ordered twenty, shortest ranking-only decision and shortest derived-cap decision. All are public. Each request gets its own input set from the prompt and supplied response except the final token.
- negative and high include every site. extra counts negative nonleaders. residual_high counts high sites left direct. Signed displacements are additional. unknown counts exact pairs including leaders outside the input set. ids and tiles count distinct unknown IDs and 1024-row tiles per request. terms minimizes 1024(d·touched size-d blocks + (2048/d)·tiles) over powers of two through 1024. B is the minimizing d.
- tests counts the words above. groups, flags and squares count maximal passing nodes, visited nodes and covered sites. center sums c. max_norm2, peak and error are maxima. All other counts add across positions or requests.
- listed, dyadic and charge minimize negative+high, tests+2·extra and tests+1026·extra+4(negative+residual_high) per target respectively, taking the first minimizer. These are alternative illustrative prices. They do not model actual proof work. count_k gives the choices per scale.

See [O0264](../../../../research/observations/O0264-vocabulary-blocks.md).
