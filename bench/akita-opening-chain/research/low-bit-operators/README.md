# Widths after integer rescaling and physical packing

Run the [causal replay](../causal-maverick/README.md). Its [instrumentation](profiles.py) launches the [same counter](profiles.cu) on both the gain-applied weights and the signed trace. For the archived run use Python with NumPy from this directory.

```sh
mkdir -p "$OUT"
python3 -B report.py ../../results/causal-maverick/all/h100 "$OUT" >"$OUT/report.log"
```

Read [width.json](../../results/causal-maverick/all/h100/width.json) in order. For each record consume the indicated number of rows of 87 little-endian unsigned 64-bit integers from [width.bin](../../results/causal-maverick/all/h100/width.bin). A trace plane combines all 24 slots. Each row has five sets of 17 bins, then the total absolute value and sum of squares. Aggregate moments using arbitrary precision.

1. Minimum two's-complement width, with zero assigned width 0 and −1 assigned width 1.
2. Exponent of two, with zero in bin 16.
3. Maximum signed width of each contiguous set of 128 values.
4. Maximum over all 1024 coefficients.
5. Maximum on each of eight residue classes modulo eight in that ring.

[The block file](../../results/causal-maverick/all/h100/masses.bin) uses the actual order of the signed source. It has 48×846 such words, one absolute sum over eight consecutive planes per block. The [script](report.py) checks their totals. The [separate results](../../results/low-bit-operators/rare.csv) use the actual interleaved A and B planes and the separate T planes, followed independently by the seven start and clip comparisons. The differences between the signed starts' absolute moments and the clipped moments count clipping without inspecting individual values when the equality condition in [the observation](../../../../research/observations/O0113-low-bit-operators.md) holds.

The [signed-block arithmetic](../../../../research/Akita/ShortBlock.lean) applies to a whole position block or to a partial sum within one response block as specified. A group width does not include its descriptor or alignment. The full weight count excludes embeddings, the setup matrix and any registration padding. The two matrix rows would need new split keys and reconstruction in the prover. The existing worker uses the three-way split for every block.
