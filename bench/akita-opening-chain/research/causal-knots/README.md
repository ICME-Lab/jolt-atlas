# Public suffix anchors for SwiGLU

Use the [fixed prompt and response inputs](../answer-proof/freeze.py), including the exact scratch fixed.json in WORK/answer-proof, and the [v16 trajectory archive](../swiglu-quality/README.md). Use the NumPy environment of [the cubic fit](../cubic-read/README.md) with the same reference hashes. No model download or new generation is needed. Run from here.

```sh
set -e
mkdir -p ../../results/causal-knots
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu screen.py "$WORK/swiglu-quality/v16" "$WORK/answer-proof"
```

[screen.py](screen.py) verifies the saved state, weight, token and target digests. Recompute each tested target with its original Gate, Up and Down codes. Fix the same first half of the input-digest order for fit. For each request use the first occurrence of the identical visible suffix including its current token. Keep the shorter initial sequences separate. Sort duplicate pairs by anchor then position. Keep all copies of a group together.

Let g be the anchor Gate at scale 2¹⁶ converted to real units, x the current Gate, t=x−g, f the anchor label converted from Q10, and y the current label. Define p=σ(g) with the exponent clipped at 16, q=p(1−p) inside (−16,16), zero elsewhere. Take b=p+gq there, zero on the negative flat tail and at g≥32, and one on [16,32). Let c=f/g for nonzero g and one half otherwise. Multiply each difference f−y+t·s by the original real Up, then apply the Q12 Down codes.

| Name | s |
|---|---|
| hold | 0 |
| half | 1/2 |
| secant | c |
| tangent | b |
| origin | b+t(b−c)/g for g≠0 and b+tq at zero |
| stable | b+tq |
| shrink | 1/2+λ(b−1/2) |
| oracle | least squares using all duplicate labels for this exact channel and anchor, zero for a null feature |

Fit λ in [0,1] separately per channel and suffix length on the fit split using squared error on the Up product. For a selected subset take the 1024 smallest sums of fit squared errors multiplied by squared Down column norm. Ties use channel order. Also evaluate all 3072 channels. For each length, layer and mode apply the actual joint Down contraction to the held differences. The reference norm is computed on four times all the held rounded output codes. Convert peak differences to real units by dividing by 4096. The diagonal loss check for the oracle covers all channels, before interference through Down, and only alternatives linear in t.

See [O0253](../../../../research/observations/O0253-causal-knots.md) for limitations. No oracle predictions can be used as causal outputs.
