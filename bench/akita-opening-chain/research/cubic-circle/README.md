# A cubic test on the fixed integer sphere

Use the local v16 export of [the quality panel](../swiglu-quality/README.md), including the six model files and the pinned SiLU lookup. From this directory run

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu screen.py "$WORK/swiglu-quality/v16"
```

The [program](screen.py) checks all ten monomials of degree at most three. It compares the layer hashes to the earlier [weight archive](../../results/ffn-gram/weights.csv) and uses the three nonzero coordinates directly, including the input preconditioner. Split the integer product entering Down at bit 23. The sum of absolute products for each binary64 multiplication is below 2⁵³. Recombine in signed i64 with a checked limit and round once. Each selected entry is independently recomputed from the original weight codes and powers using Python integers. The [ray file](../../results/cubic-circle/ray.csv) uses coincident Gate and Up for the earlier one-dimensional illustration, independently of the model.

In [layers.csv](../../results/cubic-circle/layers.csv), positive and at1024 count ordered axis and output pairs with lower bounds at least 1 and 1024 codes. Axes counts the first coordinates with any positive lower bound. Components and columns count distinct outputs with such bounds at 1 and 1024. Median uses the largest lower bound per first coordinate. Digest covers the full signed 1024 by 1024 little-endian i64 mass matrix. In [witness.csv](../../results/cubic-circle/witness.csv), i is the first coordinate and o is the output. The signed mass equals the sum of output times coefficient.

See [I0487](../../../../research/intents/I0487-cubic-circle.md), [O0200](../../../../research/observations/O0200-cubic-circle.md) and [CubicCircle](../../../../research/Akita/CubicCircle.lean). Run `lake build` and `#print axioms` in research.
