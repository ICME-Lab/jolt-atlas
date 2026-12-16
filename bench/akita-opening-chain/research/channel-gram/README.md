# Diagnosing channel changes on the original inputs

Reuse the [v16 binary captures](../swiglu-quality/README.md), [fitted masks and moments](../affine-channels/README.md), the pinned tokenizer and [Gram registration hashes](../../results/ffn-gram/weights.csv). Keep the saved answer-proof/fixed.json and reference CSV layout. Only NumPy and the Python standard library are required.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
o=../../results/channel-gram
mkdir -p "$o"
s="$WORK/swiglu-quality/v16"
f="$WORK/affine-channels"
python3 -Bu replay.py "$s" "$f" "$o"
python3 -Bu concentration.py "$s" "$f" "$o" "$ROOT"
```

[replay.py](replay.py) verifies model, input, output, mask and code digests. It recomputes every output in tiles with exact integer-valued binary64 GEMMs. The activated input to Down is split at bit 23. The original Q10 rescale is applied once. The diagnostic scores themselves use floating point. Divide the activated product residual by 2³⁰, keeping Down codes in Q12. Multiply the original rounded Q10 outputs by four for relative norms in these units. A direct Gram calculation on sampled tiles checks the projection identity.

The four strata are the first input position, other prompt positions before the first target prediction, positions predicting all supplied targets, and all input positions. Only the last stratum overlaps. The identity arm changes the activation ceiling on the same inputs and leaves all other operations fixed. The [per-layer results](../../results/channel-gram/layers.csv) contain per-position averages except where labeled otherwise. The summary pools layer averages.

[concentration.py](concentration.py) computes diagonals independently for fit 64, fit 256 and independent deletions at 256, using the stored nine moments, the selected integer coefficients and masked physical weight rows. It checks both calibration scores and the full target diagonal. The largest cells are individual position-unit errors weighted by the squared Down norm. Each token group uses its current input ID. The digit flag is membership in the ten single ASCII digit entries of the pinned vocabulary. All rankings describe these responses. They serve no fitting role. See [O0181](../../../../research/observations/O0181-channel-gram.md).
