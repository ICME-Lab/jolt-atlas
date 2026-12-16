# Split gate on the matched coordinate trajectories

Use the [original synthetic experiment](../prime-innovation/README.md) including its input clocks and results. From here run

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK" ../../results/split-gate
clang++ -std=c++17 -O3 -shared -fPIC -Wall -Wextra -Werror scan.cpp -o "$WORK/split.dylib"
python3 -Bu scan.py "$WORK/split.dylib"
```

[The driver](scan.py) keeps the same four clocks, 4096 positions, 128 channels, synthetic values, coordinate keys, patterns, gains and exponent difference cutoff 9 in every arm. For prime the shift starts at 9. For all new arms it starts at 10, doubling every retained integer clock coefficient while leaving the set of retained positions unchanged. The real comparison uses all retained unrounded updates and the original gate. A write error compares actual contributions to the current state, after including the key and gate. A query error compares the visible post-write value in the same input unit, after scaling back by its own divisor, M and g. Every prime query peak code and RMS matches the previous output. The [integer kernel](scan.cpp) checks the unscaled sums at selected positions against separate direct reconstruction, the coupled equations and errors and the accumulator budget.

For j the gate in 1/256 units, nearest and paired use H=round(8√j) along the given coordinate and c=H/128. The former uses independent nearest rounding on the two reads, the latter couples adjacent values in both. Drive uses a separately rounded c with 16 fractional bits. Adjusted uses H=floor(8√j) and the variable denominator of [I0510](../../../../research/intents/I0510-split-gate.md). Rational keeps H=128, c=1 with D=ceil(256A/j) on positive gates and no write for j=0. The last two use independent nearest rounding of the innovation and the coupled query. The gate table includes the unadjusted squared gain and the alternative drive coefficient, which does not change the feedback gain.

For the adjusted innovation pair count whether an ordinary representation r=x+C y and s=y+C z for conventional nonnegative remainders exists, with C=floor((D−B)/(B−1)). Intersect 0≤y<B, 0≤r−C y<B and 0≤s−y≤C(B−1) with y≡s mod C. Count an empty set as a mark. This diagnoses that particular encoding.

See [gates](../../results/split-gate/gates.csv), [all trials](../../results/split-gate/integer.csv) and [pooled records](../../results/split-gate/summary.csv). A pool includes the half and varied patterns with equal counts. No weights are downloaded. The repeated coordinate and clipped clock are controls.
