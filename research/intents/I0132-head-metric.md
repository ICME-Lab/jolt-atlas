---
id: I0132
from: [I0001, I0085, I0099, I0119, I0127, I0129, I0131, F0545, F0546, F0550, F0551]
keywords: [maximum inner product search, vocabulary projection, SmoothQuant, diagonal scaling, norm buckets, greedy set cover]
---

# Can model-specific coordinate scales and a better choice of representatives tighten the vocabulary bound?

[Batched maximum inner product search](https://arxiv.org/abs/1202.6101) can group queries as well as candidates. [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html) uses an equivalent diagonal transformation to balance the difficulty of quantizing activations and weights. Apply both ideas to the bound in [I0131](I0131-head-cover.md) while preserving the quantized integer inner product exactly.

Register integers for each coordinate with cⱼ dⱼ = C>0 constant. Register the norm of the vector with coordinates cⱼ wⱼ for each weight w and measure distance using dⱼ (p xⱼ − h aⱼ). The right side of the bound becomes C²(p T − h U)². Can gains or weight magnitudes identify coordinates where the ordinary norm gives a loose bound? Can a different order of testing pairwise distances let one representative cover positions both before and after it?

If assignment requires computing the maximum over the entire vocabulary first, Akita can spend less on proving digits while inference still performs all products. Evaluate those costs separately.

## Which change helped?

For all pairs of [1,001 known predictions](I0127-long-reply.md), use p=1,024 and round h to the nearest nonnegative integer. Compare the 132 known rows directly at every position. Draw a directed edge whenever the bound for a representative transfers to a target. At each step, choose the unassigned position that covers the most unassigned positions, breaking ties in favor of the earlier position. Each representative covers itself. Assigned positions cannot become representatives later. This procedure need not find a minimum cover.

See the [summary](../../bench/akita-opening-chain/research/qwen-fold/head-metric.py) and [all 20 cases](../../bench/akita-opening-chain/results/qwen3-fold/head-metric.csv). For each coordinate, take s from −2 to 2, c=2^(2+s), d=2^(2−s), C=16. Floating point helps choose candidate transformations. The actual test uses integer products by coordinate and an integer comparison involving squared slack and distance. The counts below are predictions that can reuse a bound. Widths are in ordinary norm units. The row using the request RMS needs a separate guarantee on the weight norms for that request.

| Scale estimate | Width 128, forward | Width 128, both directions | Width 32, forward | Width 32, both directions |
|---|---:|---:|---:|---:|
| Unit scale |238|308|254|327|
| Final normalization gain |240|314|255|331|
| Gain and weight column norms |241|311|256|329|
| Weight column norms alone |232|302|241|315|
| Request RMS and weight column norms |239|317|251|328|

Order had the larger effect on these data. At unit scale and width 128, 85 predictions use a later representative, leaving 693 representatives across 10 norm buckets. Width 32 gives 35 buckets and 674 representatives. As with gain scaling, 129 D tables suffice. The current GPU path processes long-input digits in batches of 6 tables. Rounding the combined count with 114 H tables to 246 gives room for 132 D tables, enough even at unit scale and width 128. Prioritize this configuration for timing.

The verifier need not receive all candidate products used in this search. For each group with representative a, invert the slack at each assigned target to obtain an upper bound on the representative's score. If the verifier can compute the minimum of those bounds per norm bucket, the prover can omit the actual maximum. Publish and bind the assignment first. This uses the availability of every token after generation.
