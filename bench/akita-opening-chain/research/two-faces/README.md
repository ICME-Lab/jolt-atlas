# I0539 on frozen FFN and attention states

Use the same QWEN, TRACE, WORK, compiled libraries and NumPy environment as [the FFN screen](../level-ffn/README.md) and [the attention screen](../level-value/README.md), with all control data present. Run here. Start with new output CSV files after changing any input. The script resumes at whole layers.

```sh
set -e
d="$WORK/two-faces"
r=../../results/two-faces
mkdir -p "$d" "$r"
cp "$WORK/level-value/mass.dylib" "$d/"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -Bu screen.py "$TRACE" "$QWEN" "$d" "$r"
```

[The script](screen.py) evaluates 36 FFN and 43 attention settings per layer. The two old rows repeat the one-step controls of step three for FFN and step four for V/O, comparing all layer digests and sufficient upper bounds. For every layer and arm recompute a chosen output from its separate terms, including a direct integer contraction over the last matrix. Check the nearest-grid inequality for every tested pair of mass exponents over all 131072 keys. In weights.csv keep one record per distinct layer and pair of exponents.

For step s, let r=2ˢ. Start from the finest integer m, using floor after adding one half. The ordinary first digit a is the nearest quotient at r with ties up. If the two endpoints a and a+m−ra overflow, subtract the same multiple of 16 on both so that the smaller lies in [−128,−113]. The Byte variant uses offset 255k, where k is zero on [−128r,127r] and floor((m+128r)/(255r)) elsewhere. After subtracting the effect of that offset, choose the feasible a nearest the original coarse value in the translated coordinates. Restore the offset before evaluation. Check the exact fine integer, signed byte faces, signed 16-bit k and a change of at most one in the coarse digit. Use a 32-bit local index for each nonzero offset.

[O0249](../../../../research/observations/O0249-two-faces.md) interprets the counts. In the per-layer files worst is the largest absolute coordinate error in Q10 units. In summary.csv worst is a layer-relative norm. Miss counts columns failing the sufficient bound after reserving 2⁶⁰ for the incoming prefix. The unscaled signed bounds can exceed 64 bits. See also the [axiom report](../../results/two-faces/axioms.log).
