# Public reciprocal terminal

[The contraction](../../../../research/intents/I0295-dual-evaluation.md) uses factorial shifts, an inverse series for the reversed high polynomial and transposed products. [The comparison](../../../../research/observations/O0118-dual-evaluation.md) separates the common masks and offline data from the two online methods.

Run from this directory using an empty scratch directory WORK. Enable assertions throughout.

```sh
c++ -O3 -Wall -Wextra -Werror -std=c++20 verify.cpp -o "$WORK/verify"
"$WORK/verify" > "$WORK/operations.csv"
cmp "$WORK/operations.csv" ../../results/dual-evaluation/operations.csv
c++ -O2 -Wall -Wextra -Werror -std=c++20 -fsanitize=address,undefined -fno-sanitize-recover=all verify.cpp -o "$WORK/check"
"$WORK/check" > "$WORK/checked.csv"
cmp "$WORK/checked.csv" "$WORK/operations.csv"
```

The last four columns give the two extension values, real component first. For widths at most 128 on the low axis, also compare against individual inverses. A zero-weight pole must still fail. An inactive padded key beyond the last partial row is allowed.

For the [original reader](../direct-bins/README.md), use DIRECT_CHECK pointing to its prepared standalone check directory, with the Akita and locked Cargo dependencies available offline. Use fresh build and reader directories. The test uses the public archive, checks sizes and hashes and rewrites only the scratch reader and the local replay results. It runs the two methods together, the new method alone, then two independent changes in the values consumed by the original equation.

```sh
ulimit -s 65520
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=2
python3 -B archived.py "$DIRECT_CHECK" "$WORK/target" "$WORK/reader-build"
```
