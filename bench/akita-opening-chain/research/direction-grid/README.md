# Independent direction digits on frozen FFN and attention states

Use the [two-face setup](../two-faces/README.md), including the fixed p1001 inputs, pinned original BF16 weights, the [widened prefix](../level-ffn/README.md), the [attention mass library](../level-value/README.md) and the earlier controls. Start with an empty scratch directory for a new choice of inputs or dependencies. From this directory run

```sh
set -e
d="$WORK/direction-grid"
r=../../results/direction-grid
mkdir -p "$d" "$r"
cp "$WORK/level-value/mass.dylib" "$d/"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu screen.py "$TRACE" "$QWEN" "$d" "$r"
```

[screen.py](screen.py) resumes at complete layers. It uses the original two-face rounded matrix digits with the common public offsets restored. At h=8 write H=2ʲA+J with A nearest and ties up. At base label resolution p=m−si−tk the split arm multiplies A by the label at p+j and J by the one at p. Retain no label at negative resolution. Trim omits the mixed matrix term even when its upper label is available. For j=0 the full H uses the label at p. For the attention threshold control, choose the threshold at m+j but use full H and just the resolutions of the base grid. Recompute the signed diagonal at every retained attention level. The table check repeats all 231 resolution pairs through 20 bits over 131072 gap entries.

For each layer and setting recompute a chosen output using the difference of labels and an independent final integer contraction. For each earlier grid in common require the same output digest and cap. Compare the direct estimate from the two radii with the difference estimate using the full H, take the smaller bound per output and charge the maximum shift 2^max(0,26−E). Miss counts columns beyond P−2⁶⁰−1. In the layer files worst is the largest absolute coordinate error in Q10 units. In summary.csv it is the largest layer-relative norm. The reference and limits are described in [O0252](../../../../research/observations/O0252-direction-grid.md).
