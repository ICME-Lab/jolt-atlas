# Five strips and the sparse upper shift

Use the same archived inputs as [the square](../short-pair/README.md) and the controls of [the dense replay](../feedback-cover/README.md). Run from this directory with assertions enabled, Python 3.12 and NumPy 2.5.5. On macOS use

```sh
set -e
mkdir -p ../../results/five-strips
d=$(mktemp -d)
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-trap=undefined -ffp-contract=off -dynamiclib -fPIC strips.cpp ../feedback-cover/replay.cpp -o "$d/strips.dylib"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu scan.py "$ROOT" "$d/strips.dylib"
```

[scan.py](scan.py) evaluates the data loops in [the former tree](../pair-types/scan.py) and [the feedback controls](../feedback-cover/replay.py) with new reductions. It uses the previous maxima, ties and row counts or integer trajectory digests as checks. B=65536. Use A=n=255 on the former and A=2g−1, n=127 on the latter. [strips.cpp](strips.cpp) checks an ordinary encoding first, then tries left, right, bottom and top in order. On a miss the free option chooses the last first offset only for R≥D−A and uses the shifted second bin only for S≥nB. It encodes the site payload as 4c+2e+δ. The tail option needs just one flag at each listed address. Its count is zero by construction on the square.

For each case and role in classic.csv concatenate the original arrays in stage order, flattened by row and pair in memory order. In feedback.csv use one array per trajectory in time, channel order. For each code choose k in 0…26 minimizing total Rice bit length with ties toward smaller k. Send k in one byte and the list count in four little-endian bytes. For the gap of skipped positions send the quotient by 2ᵏ in unary zeros then one, then the low k bits and the payload. Pack low bit first. Zero-pad to a full byte at the end. Check the reconstruction and save sizes and SHA256 of these actual buffers. The tree comparison uses the earlier logical format. The result files contain no address lists.

See [O0247](../../../../research/observations/O0247-five-strips.md) and [the axiom audit](../../results/five-strips/axioms.log).
