# I0526 — offsets inside the original head cells

Use the [raw-head trace and pinned BF16 checkpoint](../raw-head/README.md) and the committed [head-cell results](../../results/head-cells/use.csv). Run from this directory with NumPy and no disabled assertions.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ../../results/head-tiles
python3 -Bu tiles.py "$ROOT" "$QWEN" >../../results/head-tiles/tiles.log
```

[The test](tiles.py) checks the entire prime list and uses the original thresholds. Test the predecessor, start, last and successor of each offset interval modulo P, including candidates beside the other half. Check signed digit membership and reconstruction at every hit. At actual inputs recompute the exact projections by binary64 products of integers with a bound below 2⁵³ on all absolute partial sums. Check the energy bound before unsigned accumulation. Each [head digest](../../results/head-tiles/heads.csv) concatenates the little-endian u16 label and four little-endian signed i16 words in time order, starting with the low word. Label 2i is the left choice of zero-based cell i, 2i+1 the right. Select the left when both work. The cap layout uses every cell whose lower endpoint is at most the registered ceiling. The [bit counts](../../results/head-tiles/widths.csv) give the logical exponent of the dyadic subinterval, before padding.
