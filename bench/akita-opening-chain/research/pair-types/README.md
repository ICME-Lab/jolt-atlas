# Exact types on the original pairs

Use [the short pair inputs and counts](../short-pair/README.md). From this directory run

```sh
mkdir -p "$WORK" ../../results/pair-types
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC pair.cpp -o "$WORK/pair.dylib"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scan.py "$ROOT" "$WORK/pair.dylib"
```

[scan.py](scan.py) checks every state and attention numerator maximum, the state tie counts and the exact direct miss totals. [pair.cpp](pair.cpp) builds bit sets for all nontrivial positions using intervals from [I0497](../../../../research/intents/I0497-pair-types.md). A scalar reconstruction checks the selected type at every position. The independent check on the first two rows of each call enumerates all 2048 options on the nontrivial positions. Order c by 0,255 then eight-bit reversals of 1 through 254. Within c order by swap bit, first endpoint bit and reflection bit as the three bits from high to low.

At each node split only on an empty intersection. Choose the first surviving rank. For a public tree encode rank zero as a single zero bit, a split as 10 and a positive rank j as 11 followed by its Elias gamma code. For a concealed type send one partition flag at every node above width one. The entropy column uses empirical split rates per depth and excludes the cost of describing these rates. All other formats use logical counts. See [O0209](../../../../research/observations/O0209-pair-types.md).
