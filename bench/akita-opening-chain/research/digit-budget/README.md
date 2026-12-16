# Direct fixed-point conversion for a signed Akita product

See [the scalar problem](../../../../research/intents/I0408-radix-atoms.md), [the row certificate](../../../../research/intents/I0409-mass-prices.md) and [the findings](../../../../research/observations/O0135-digit-budget.md). Use Python 3.12 with NumPy 2.5.5, a C++17 compiler and an existing [Qwen3-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). No weight files are written. The catalogs use the two executables from [model-mask](../model-mask/README.md) with the same pinned Akita revision. On Apple silicon, from here, set MODEL to the local checkpoint, BIN to the release directory with both executables and WORK to an empty scratch directory.

```sh
set -eu
mkdir -p "$WORK/out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
clang++ -O3 -Wall -Wextra -std=c++17 -dynamiclib allocate.cpp -o "$WORK/allocate.dylib"
python3 -B screen.py "$MODEL" "$WORK" "$WORK/out"
python3 -B axes.py "$MODEL" "$WORK/out"
python3 -B cost.py "$BIN/traceplan" "$BIN/shift16" "$WORK/out"
```

## Three independent calculations

- [screen.py](screen.py) checks the checkpoint SHA-256 and the existing ordered Q10 projection digest. It compares the C++ path against a separate shortest-path and min-plus calculation on 128 four-element rows at each budget 0 through 8 for two radices. Every main scan covers 28 layers in q, k, v, o, gate, up, down order, in row-major contiguous blocks. The head is outside this scan.
- [axes.py](axes.py) uses ordinary nearest rounding throughout, independent of the budget solver. It recreates [the physical order](../qwen-fold/columns.rs#L458-L527) of the 36 panels from the BF16 weights, checks the historical projection and vocabulary hashes at Q10 and leaves the vocabulary at Q10 in all tests. A 24-bit address uses ten column bits, one tile bit, ten row bits and three tile bits, from least to most significant. Each listed subset is held out as the common multiplier index. The other bits select a group. Padding participates as zero. A result over this partition is for a common-point opening, independent of the order in which inference used the coefficients.
- [cost.py](cost.py) uses the physical sizes from [I0311](../../../../research/intents/I0311-model-mask.md) with sixteen product lanes, comparing signed direct weights, a signed two-component product and a registered table padded to power-of-two height with four translated 16-bit limbs per field element. Registration is priced with the ordinary planner and with a pinned 16-bit basis. Every repeated catalog is checked against [the earlier geometry](../../results/model-mask/catalog.csv). Product lengths for 128, 256 and 512 select different image maps. A cost row alone says nothing about whether an actual weight layout passed its range test.

## Columns in the results

For [the matrix detail](../../results/digit-budget/matrices.csv) and [totals](../../results/digit-budget/summary.csv), b is the radix, q is the fractional bit count, m the group width, n the number of weights. Mass and paid count the units on the unrestricted and retained paths. Binding counts blocks where the former exceeds capacity. Lossy counts blocks, worse counts coordinates and both require a strict error increase. Changed includes ties. Reference rounding uses floor(x + 1/2) including negative x. Maxima, energy and SSE are in grid units or their squares. RMS is in original weight units. Rel is the ratio of the error and BF16 weight Euclidean norms. Upper cut and high cut count truncations before reaching units and at 576 respectively. Max price is the largest next unused gain. SHA-256 is for the converted little-endian signed 16-bit stream.

[allocate.cpp](allocate.cpp) precomputes the nearest signed path from the original scaled BF16 value in double precision for this checkpoint. At equal absolute residuals it takes the larger atom for a positive remaining target. This includes the terminal positive half tie. Equal-cost removals within a level discard later columns first. Every block checks the smallest retained and largest unused gain and total paid units. The Lean scalar optimality result concerns radix 24 with three places. The two-place radix-20 control uses the same numerical checks. No equivalence between the executable and the Lean definitions is assumed.

In [axes](../../results/digit-budget/axes.csv) and [individual panels](../../results/digit-budget/panels.csv), maximum is the largest group mass. Symmetric peak and over count use public digits bounded by b/2. Peak, over and excess use the exact independent interval [−b/2,b/2−1]. Unavoidable counts panels whose total mass alone violates the aggregate necessary inequality for this fixed signed representation under that interval. It is a lower bound for partitions within a panel. It does not exclude changing the representation or using actual public correlations.

[Cost](../../results/digit-budget/cost.csv) links W, Z and T by index to [catalog](../../results/digit-budget/catalog.csv). First and recursive are separate witness counts. Setup counts estimated field elements. Packet includes estimated proof payload and disclosed image bytes. The results omit coefficient construction, reductions, trace stages, and other transcript bytes. No model files, live proof or GPU timings are needed for this cost calculation.
