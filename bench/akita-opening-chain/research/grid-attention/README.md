# Fused Q/K and integer mass validation

Run [grid-operators](../grid-operators/README.md) and [grid-phase](../grid-phase/README.md) once in a clean WORK directory. Use the documented model, corpus and local MLX environment. Keep the three fitted binary tables, validation data and BF16 log probabilities in the respective scratch directories. From here run

```sh
set -eu
mkdir -p "$WORK/attention-results"
python3 -Bu attention.py "$MODEL" "$TEST" "$WORK/grid-operators" "$WORK/attention-results"
python3 -B summary.py "$WORK/attention-results"
```

Use fresh scratch space per version. [attention.py](attention.py) caches one JSON file per arm. Each of twelve validation windows starts with an empty cache. Score the last 128 positions at full vocabulary. The model, validation token stream, mixed projection codes and fitted binaries have digest checks. The first two Q/K controls round separately (two_round) and once after multiplication (q10q4). Both use directly rounded Q10 gains and Q4 phases. The q5q5 and q7q7 arms round both factors from the original, and joint arms use the specified total fractional bits. Q7 allows the phase value 128. The fitted box ends at 127.

All first seven use the Q14 reciprocal, a Q8 SiLU input and output, and a Q11 exponential capped at 2047 on a spacing of 16. For the remaining arms keep joint10. The e and s suffixes give exponential fractional bits and the log₂ spacing. At 16 bits the peak is 65536. Start with unit spacing in raw, then apply [mass adjustment](../../../../research/intents/I0414-mass-grid.md) in grid. Check its arithmetic on a separate array of boundary and random masses before the sweep. The last controls change projection weights or gate precision, or increase the fused final shift separately for Q and K, reducing the gap shift by their sum.

The [summary script](summary.py) uses 20000 paired bootstrap replicates by window, resampling four windows per length with replacement at seed 28047. Each reference is listed explicitly. These descriptive intervals have no correction for selection or multiple comparisons. [Validation](../../results/grid-attention/validation.csv) records prediction hashes, loss in nats and KL from the original BF16 model. [Trace](../../results/grid-attention/trace.csv) records local counts before any downstream feedback within the same attention operation. The d columns refer to added diagonal mass and excess is the maximum of 65535d−4Z. Gap overN counts all live integer gaps at least 2^N before addressing the exponential. Positive counts nonzero exponential weights. The paired adjustment differences hold Q,K,V fixed within that operation. Successive layers run on the actual activations of each arm.

See [the comparisons](../../../../research/observations/O0142-grid-attention.md).
