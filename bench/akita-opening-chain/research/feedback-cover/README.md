# Variable feedback divisors

Run from this directory with Python 3.12, NumPy 2.5.5, a C++17 compiler and the [prior control data](../../results/packed-feedback/integer.csv). Keep assertions on. For the local macOS build use

```sh
set -e
mkdir -p ../../results/feedback-cover
d=$(mktemp -d)
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -fPIC -dynamiclib -fsanitize=undefined -fsanitize-trap=undefined replay.cpp -o "$d/replay.dylib"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu replay.py "$d/replay.dylib"
```

[replay.py](replay.py) takes the clock routine from the [prime control](../prime-innovation/scan.py), with slow, mid, unit and jump increments 1186, 206876041, 4299629200 and 68719476736 respectively. A row has exponent n and mantissa s. Omit writes with lag greater than nine exponents. For real unit directions k,q accumulate A⁻ as the sum of kᵢuᵢᵀ multiplied by 2 raised to nᵢ−n, excluding the current time. Use u=(j/256)(sV−kᵀA⁻), returning qᵀ(A⁻+kuᵀ)/s. The continuous control in [replay.cpp](replay.cpp) stores 512 times that bank in binary64.

For the integer version let P⁻ be the sum of HᵢUᵢᵀ at weights 2 raised to 9+nᵢ−n. For gain G, key H with target radius h and query Q with radius 128 use

    m=512s h G V−HᵀP⁻
    U=nearest(m/D)
    L=QᵀP⁻+512(QᵀH)U
    Y=nearest(L/8388608).

Ties go upward. Compare 128Y/(G s) to the reference. The exact divisor is D=131072g. At j=0 take g=1, h=0. At j>0 start with g=h=j. For r16, r32, r64 and finest double h and quadruple g until reaching the target radius (256 for finest) or exhausting g≤256. The modified stride control uses h=j and increases D by the least nonnegative amount making D−65536 divisible by 511. Recompute decisions with NumPy floor division and check selected bank contractions directly over the prefix with 128-bit accumulators. The saved digest covers contiguous little-endian signed int64 U then Y.

Use seeds 406270 through 406273, one per clock, restarting for each pattern. For coordinate keys and queries, use a shared random basis vector with gate 128 or random 0…256. Weak repeats the first coordinate with j=1 and fixed alternating unit values across the channels. Hard repeats it with j=256 and values alternating ±4096 in time. For dense inputs use normalized Gaussian directions with q=k or independent and a permutation of the gate cycle. Low uses q=k with random gates 1…16. Tiny repeats one dense direction with the values and gate of weak. Otherwise use independent uniform integers in [−4096,4096]. Round direction components to nearest in magnitude. Until the norm fits, decrease a positive magnitude minimizing squared error increase per unit of removed squared norm.

The bit count uses the first bank whenever possible. Free counts sites covered by both. A value −1 denotes an inapplicable count. See [O0246](../../../../research/observations/O0246-feedback-cover.md) for scope.
