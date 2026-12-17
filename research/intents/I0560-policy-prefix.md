---
id: I0560
from: [I0001, I0085, I0090, I0281, I0432, I0485, I0559, F0189, F1913, F3301, F3773, F3774, E03929, E03930, E03932, E03935, E03937]
keywords: [nucleus sampling, top K, public output, vocabulary projection, tie breaking, first maximum, monotone sum, integer ceiling]
---

# How much of the ordered top list determines one policy decision?

The [provisional readout](I0559-connected-claim.md) needs the noise-adjusted winner among the first k tokens of an ordered list of length L=20. k is selected by the 0.8 pivot at temperature 0.7, capped at L. The noise for each token is fixed independently of the claimed list. Keep every source and response row. This question concerns an exposed prefix and the policy decision alone. Exact public top probabilities, the full log likelihood and a private sample require different outputs.

Retain m≤L leaders. Prove each ID and exact rounded score, strict order with smaller ID first on ties, and a single combined ceiling for all other raw scores. The weakest ranking ceiling on a rounded outsider is the mth value minus the earlier-ID penalty. It can be strengthened to a public integer u no higher than the last leader. Cap each unknown positive weight by the weight at u and each below by zero. Use the ordinary monotone total on both completions and the actual prefix cumulative sums to bound k between a and b. If b≤m and the best perturbed token among a leaders still wins among b, the decision is determined. Setting a=b also fixes the pivot. Use all L entries as the fallback.

When the ranking ceiling alone is too loose the verifier can choose the greatest integer u satisfying the decision test by monotone search. This need not equal any actual score. It does tighten every ordinary score proof, making an [approximate projection](I0485-coarse-winner.md) more likely to require exact exceptions. Price both terms.

## Certificate boundary

For integer stride d>0 write q(x)=floor((x+floor(d/2))/d). Use the closed raw interval from dy−floor(d/2) through d(y+1)−1−floor(d/2) for each public score y. At the last leader w set the outsider's rounded bound to min(u,y−[i<w]). One upper comparison at the associated raw endpoint enforces both. Internal order and the last leader exclude repetitions and certify every ID against any actual top-L list. The inputs to these tests must be lifted integers from the same query.

For each bound the cumulative array through the upper pivot must coincide with the actual cumulative array there. Appending entries beyond a known prefix must not re-associate its sums. The total reduction can differ from the cumulative operation if it is monotone and the same total reduction is used on the two fixed-length endpoints. Use the first index reaching the threshold or L at the cap. When no upper pivot is established by rank m<L the certificate cannot be used. Verify the first winner at the upper count and its presence at the lower count. Ties on noisy scores favor the earlier rank. The [full check](../observations/O0261-connected-claim.md) shows a substantial difference in disclosed lengths on this panel. The field tests and the cost of an outsider bound have yet to be connected.

[F3776–F3784](../Akita/PolicyPrefix.lean) and the [axiom audit](../../bench/akita-opening-chain/results/policy-prefix/axioms.log) establish these implications with a monotone total, authenticated raw cells and the common tape scores as premises. They do not assert numerical monotonicity of unverified code.
