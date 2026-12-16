# Short rectangle controls

Use the environment and ROOT of [the guarded normalization study](../guarded-norm/README.md). From this directory run

```sh
set -e
mkdir -p ../../results/short-rectangle
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC filters.cpp -o "$WORK/filters.dylib"
python3 -B probe.py "$ROOT" "$WORK/filters.dylib"
```

[probe.py](probe.py) reconstructs every Q10 state and normalized output. Take the signed low 16 bits. Use the first 64 digest bits in little-endian order of separate domain strings for the PCG64 signs, MT19937-64 filters and comparison point. The [kernel](filters.cpp) uses individual bits for the dense alphabet. For a fixed weight it partially shuffles an index list using rejection sampling. Each new shuffle can start from the previous permutation because a uniform sample of positions gives a uniform subset of its entries. The choices are for arithmetic replay only. Do not substitute these short seeds for the independent symbols in [I0491](../../../../research/intents/I0491-short-rectangle.md).

For lengths b,c and weights f,g, a matrix with r rows and n=1024 columns takes r·n·g additions to form the row polynomials, then r·c·f additions for the outer shifts. Count initial additions into zero. The inner signed 32-bit partials have magnitude at most 1024·32768. Each output coefficient sums fewer than 1024·4096 such partials in 64 bits. The independent check first evaluates the words modulo P, then reads the signed matrix directly. Response lengths use b+c−1 integers at four bytes each, counting only accepted lists. The common padded proof can require the remaining coefficients to be zero. The report omits any encoding overhead, fallback proof, high correction, extra opening and random-word cost. See [O0203](../../../../research/observations/O0203-short-rectangle.md) and [the Lean module](../../../../research/Akita/ShortRectangle.lean).
