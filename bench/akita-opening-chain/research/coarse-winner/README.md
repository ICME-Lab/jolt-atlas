# Exact output checks with an auxiliary input

Use [I0485](../../../../research/intents/I0485-coarse-winner.md), [CoarseWinner](../../../../research/Akita/CoarseWinner.lean) and [O0197](../../../../research/observations/O0197-coarse-winner.md). Run here with Python and NumPy. ROOT contains the original [p1001](../qwen-fold/README.md) with model, hints, request and w28.i16 through w37.i16. SPLIT is the pmax directory of the split packed-state control used by the [folded cover audit](../folded-cover/audit.py). Its public state starts with 1024 rows of 1024 little-endian signed i32 normalized coordinates. The public hints start with the i16 embedding matrix and end with the 1001 representative labels. The prover directory contains the ten original vocabulary tiles. The two runs take the same request.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu input.py "$ROOT" "$SPLIT" > ../../results/coarse-winner/control.log
python3 -Bu screen.py "$SPLIT"
```

The first program reconstructs every final row and compares the output to the stored rows. The second checks the registered vocabulary digest, every input embedding, the first maximum after rounding and before rounding, and every coarse comparison on the nine grids. With the input checks the sum of the absolute products in a dot product is below 2⁵³. Binary64 GEMMs therefore accumulate exact integers. All thresholds, comparisons and radius ceilings are integer computations.

[control.csv](../../results/coarse-winner/control.csv) uses rounded integer logits for the minimum in the rounded arm and raw units for top thresholds. In [positions.csv](../../results/coarse-winner/positions.csv) position 0 uses row 23 of the request. For each judgement fewest minimizes the combined tails, unknown minimizes tails outside the 132 seen rows. Both replay the entire comparison, checking the norm inequality and exact decisions. In [summary.csv](../../results/coarse-winner/summary.csv), exact_max and exact_ge24 are recorded on these two replays and zero placeholders for individual scales. The positive and negative extrema include winners. Counts of tails exclude them. Outside IDs counts the union. The public sparse work and time to select the scales remain chargeable.

In research use `lake build` and `#print axioms` on each declaration.
