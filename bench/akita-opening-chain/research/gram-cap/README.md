# Certifying operator norms at registration

Use the original [raw QK snapshot](../raw-head/README.md) in QWEN, the saved registration bounds and the [lattice code](../norm-lattice/README.md). Run in this directory.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B iterate.py "$QWEN"
python3 -B units.py "$QWEN"
```

The [iteration](iterate.py) forms the first Gram by splitting integer products in base 65536 as in the [earlier scan](../raw-head/bounds.py). At each additional step the signed matrix passed to the binary64 product has 128 columns and entries below or equal to 2²² in absolute value. All bounds use exact integer arithmetic. The diagnostic spectrum does not participate in classification.

The [units script](units.py) tests layer radii and V weight scales. It checks both sides of the defining weight rounding inequality and prices the output against the common r20 mass. The trial update replaces 2³² by 4294639621 in the division and assumes a correction of magnitude at most 127. The last column is only a room calculation under that assumption.

Read [I0478](../../../../research/intents/I0478-gram-cap.md) and [O0192](../../../../research/observations/O0192-gram-cap.md). Run `lake build` from research and inspect `#print axioms` on [GramCap](../../../../research/Akita/GramCap.lean).
