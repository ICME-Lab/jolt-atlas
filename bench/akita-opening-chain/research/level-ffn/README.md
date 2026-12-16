# I0533 — three-factor FFN on frozen input histories

Use the checkpoint and TRACE parent from [raw head](../raw-head/README.md), the [prefix stage](../prefix-history/README.md) library in WORK/prefix-history and NumPy. From this directory run

```sh
set -e
d="$WORK/level-ffn"
r=../../results/level-ffn
mkdir -p "$d" "$r"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -Bu screen.py "$TRACE" "$QWEN" "$d" "$r"
```

[screen.py](screen.py) takes each of 28 p1001 inputs just after the original attention update. Normalize at the old D=2³², h=8 for every comparison. Fold the BF16 post-attention gain into Gate and Up. Use the registered g18 Gate code with column shifts. The Up and Down grids in the test use all digits of the direct finest rounding. Each digit after level zero is the centered remainder of a nearest quotient with ties upward. The actual signed widths of the initial coefficients are reported separately.

Compute the continuous activation on each raw address with NumPy binary64 and the specified tails. Round it directly to the requested level. The unrounded reference retains the same activation before quantization. Integer matrix products use exact binary64 partials below 2⁵³, splitting large operands before signed reconstruction. Re-evaluate one output of each layer and arm by summing over the two level indices in the opposite order with Python integer accumulation. The direct envelope uses the width-1024 input energy guard and all matrix rows. Include every result even where this sufficient bound misses.

[Summary](../../results/level-ffn/summary.csv) uses E for the exponent per Q10 unit, s for radix log and L for the retained level. RMS and worst use Q10 code units. Relative, median and largest use ratios, before conversion to percent. [O0242](../../../../research/observations/O0242-level-ffn.md) describes the actual comparison. See [I0533](../../../../research/intents/I0533-level-ffn.md) and [the Lean audit](../../results/level-ffn/axioms.log).
