# I0569 — bracket the minimum rank of each exact support

Use the [I0568 fixtures](../star-opening/README.md), with the original [star certificates](../../results/star-opening/items.csv) and the same MLX and NumPy environment. No cloud computation or new weights are needed. Run from this directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ../../results/support-rank
python3 -Bu scan.py "$WORK/vocabulary-proof" "$WORK/connected-claim" ../../results/support-rank
```

[scan.py](scan.py) replays the original incidence builder, including exact projection checks. It checks the entire support against the previous certificate before changing the tags. It records token IDs unchanged and encodes time t by −1−t. A single neighbor allows removal of its whole opposite star. Put that pivot first if the time has degree one, last if the ID has degree one. When no such leaf remains, merge identical neighborhoods on each side, retaining the original members for expansion of every subsequent factor.

On the residual graph use a minimum cover and try both orientations of [the zero-sum construction](../../../../research/intents/I0569-support-rank.md). Keep the shorter list of factor entries. For the lower bound try 40 seeded traversals of the residual graph using the smallest degree vertex. Discard its competing neighbors to obtain a triangular submatrix. Only the final checked certificates matter. Reconstruct the sparse integer product and test equality of its entire support modulo the prime, including every possible fill entry. Check the diagonal, lower triangle and both endpoint lists against the original graph.

The per-request digest covers compact JSON containing the ordered triangular witness and the sparse factors in evaluation order, each represented by two sorted lists of index-value pairs. The original inputs are sufficient to regenerate both. Pivots counts leaf removals. Twins counts deleted duplicate representatives. Core match and core tri count the remaining matching and the best residual triangle. Factor terms counts both sides of each rank-one term including pivot copies. New inputs counts distinct live IDs missing from the output graph. Extra lower records whether that graph permits an independent last pivot for the input. Tied counts use a separate embedding column. See [O0270](../../../../research/observations/O0270-support-rank.md).
