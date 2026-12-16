# Lift the isolated Q12 update through the full energies

Use the same [28 frozen inputs](../ordered-filter/README.md), model and libraries. Build the signed projection library as in [the block test](../block-filter/README.md) and name it block.dylib. From this directory run

```sh
set -e
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ../../results/guarded-update
python3 -Bu scan.py "$ROOT" "$QWEN" "$WORK/cap.dylib" "$WORK/mass.dylib" "$WORK/block.dylib"
```

The driver calls the [same frozen-layer routines](../virtual-value/measure.py), matches every next-state low hash, checks the numerator magnitudes against [the earlier bounds](../../results/ordered-filter/caps.csv) and evaluates the [full energy guard](../energy-guard/README.md) at every row. The raw limit is floor((P−1−C−D/2)/D) with C maximal in the layer. The signed guard always uses the original 8388607. Endpoint counts include both endpoints for these isolated edges.

Reproduce three trials at each width with the [existing block function](../block-filter/scan.py), using the reported panel and trial label in place of the case identifier. The arrays in next, pair and joint contain X′ alone, X followed by X′, and X followed by X′ and Y respectively within each layer. For next only, assume the incoming endpoint is already known. Both source signs and labels use simulation randomness. Every transpose check is independent of the bucket accumulation. The [projections](../../results/guarded-update/projections.csv) count an uncompressed signed reply, the additional 16-bit lows and operations. The [layer table](../../results/guarded-update/layers.csv) contains all energy, margin and hash checks. These are arithmetic tests. No Akita proof is timed.
