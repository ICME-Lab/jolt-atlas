# Reusing partial choices in the two mean equations

Use the ten inputs in the [guarded norm setup](../guarded-norm/README.md) and [the previous results](../sparse-mean/README.md). From this directory run

```sh
mkdir -p ../../results/mean-patterns
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B scan.py "$ROOT"
```

[scan.py](scan.py) measures the half and doubled forms separately on the full original histories. It packs the forced lower and upper tails in little-endian feature order. For the doubled input check the smaller forced set count against the earlier even scale. Directly verify containment and exclusion on every packed word after assigning and complementing patterns. Use an integer feature direction and signed row weights to check the weighted correction also by an explicit histogram. The hashes are for the index and orientation assignments.

The pair order gives priority to the most constrained rows, with input order for ties. In forward use original order. For one_orientation do not complement a nonuniform prescription. For fixed prefill a complete 128-entry Walsh character table and append new descriptors only for rows it cannot cover. Uniform-compatible rows always use zero and the appropriate orientation. A pattern costs 16 public bytes unless it is already fixed. A late histogram of extension values would cost 16 bytes per entry if sent in full. The early counts are for r,u,k and optionally h, with v determined virtually and signed offsets as necessary. They exclude opening geometry.

See [I0495](../../../../research/intents/I0495-mean-patterns.md), [O0207](../../../../research/observations/O0207-mean-patterns.md) and [the Lean module](../../../../research/Akita/MeanPatterns.lean).
