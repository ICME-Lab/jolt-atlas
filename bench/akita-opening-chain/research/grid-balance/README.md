# Qwen3 gain interventions at fixed projection codes

Use the [grid-aligned validation setup](../grid-aligned/README.md), the [phase-gram calibration](../phase-gram/README.md) and their scratch paths. The script reads checksums and control summaries from the repository. After producing the validation reference log probabilities in grid-operators, run from here

```sh
set -eu
mkdir -p "$WORK/balance-results"
python3 -Bu balance.py "$MODEL" "$TEST" "$WORK/grid-operators" "$WORK/balance-results"
```

Use fresh balance-*.json caches for every arithmetic version. [balance.py](balance.py) builds the same mixed projections, Q8 gate and 65536-peak exponential with diagonal mass adjustment for all twelve new variants. The 12 prefixes are the previously used validation windows. In the joint and separate gain refits the Q/K reciprocals and other normalizations use Q14 precision. Rotation is fused with normalization, with total shift 14+p. Restore the 64 by 28 by 4 gain file for each fitted arm. Hold each public phase file fixed. Controls named r14p10 and sXY are copied into the summary from [grid-aligned](../../results/grid-aligned/validation.csv). The joint 10 and Q5/Q5 arms in this comparison have a different exponent table from the first screen of [O0142](../../../../research/observations/O0142-grid-attention.md).

For bXY keep the same Q8 phases, shaped root division and Q16 trunk reciprocals as sXY. At each layer and pair of rotary channels take A and B to be the Euclidean norms of the original query and key gain pairs respectively. All are nonzero. Set λ=sqrt(2^(X−Y) B/A) and use gains RN(256 λ Q), RN(256 K/λ) before applying the unchanged row divisor and shifts. Restrict λ to [1/16,16] intersected with the common signed gain box as in the script. No clamp was active. Only fixed gain codes change. Digest order is layer, role Q then K, coordinate, signed little-endian int16.

See [gains](../../results/grid-balance/gains.csv), [validation](../../results/grid-balance/validation.csv), [trace](../../results/grid-balance/trace.csv), and the [summary](../../results/grid-balance/summary.csv). Paired intervals are percentile bootstrap intervals on mean window KL differences with 30000 draws of 12 windows each and NumPy seed 2944. Comparisons use the ref column. The heads and lengths are those of the full forward model. The separate [range study](../head-budget/README.md) covers arbitrary input envelopes.
