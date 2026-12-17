---
id: I0560
from: [I0001, I0085, I0090, I0281, I0432, I0485, I0559, F0189, F1913, F3301, F3773, F3774, E03929, E03930, E03932, E03935, E03937]
keywords: [nucleus sampling, top K, public output, vocabulary projection, tie breaking, first maximum, monotone sum, integer ceiling]
---

# How much of the ordered top list determines one policy decision?

The [provisional readout](I0559-connected-claim.md) needs the noise-adjusted winner among the first k tokens of an ordered list of length L=20. k is selected by the 0.8 pivot at temperature 0.7, capped at L. The noise for each token is fixed independently of the claimed list. Keep every source and response row. This question concerns an exposed prefix and the policy decision alone. Exact public top probabilities, the full log likelihood and a private sample require different outputs.

Retain m≤L leaders. Prove each ID and exact rounded score, strict order with smaller ID first on ties, and a single combined ceiling for all other raw scores. The weakest ranking ceiling on a rounded outsider is the mth value minus the earlier-ID penalty. It can be strengthened to a public integer u no higher than the last leader. Cap each unknown positive weight by the weight at u and each below by zero. Use the ordinary monotone total on both completions and the actual prefix cumulative sums to bound k between a and b. If b≤m and the best perturbed token among a leaders still wins among b, the decision is determined. Setting a=b also fixes the pivot. Use all L entries as the fallback.

When the ranking ceiling alone is too loose the verifier can choose the greatest integer u satisfying the decision test by monotone search. This need not equal any actual score. It does tighten every ordinary score proof, making an [approximate projection](I0485-coarse-winner.md) more likely to require exact exceptions. Price both terms.
