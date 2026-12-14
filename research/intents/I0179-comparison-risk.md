---
id: I0179
from: [I0001, I0009, I0107, I0130, I0147, I0150, I0165, I0167, I0168, I0170, I0172, I0175, I0178, F0307, F0534, F0884, F0887, F0888, F0889, F0890, F0955, F0956, F0976, F0989, F1025]
keywords: [conditional soundness, product comparison, LogUp, first false claim, random tape, pole budget, histogram, adaptive sections]
---

# Does sharing the largest trees change the collision budget of the lookup comparisons?

[Earlier analysis](../../bench/akita-opening-chain/hundred.md) partitions product comparisons. [FlashProve's soundness map](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/SOUNDNESS-PROOF-MAP.md) treats transitions and fresh hash queries separately. [LogUp-GKR](https://opencryptology.org/2023/1284) reduces the rational comparison itself. Use the [adaptive section bound](../Akita/Suffix.lean) and the [late comparison](../Akita/LateResidues.lean) to check one well-defined part of the new protocol.

## Event and order

Freeze the actual scalar keys, claimed count polynomials and high-word directory before their shift challenges. Require the bitness and total checks to hold as integer statements. Let A be the other random tape, including each scalar shift. Each shift must have uniform marginal distribution over A. Let the final two field elements be the late pole and offset. The late table and original query weights can depend on A, never on those two draws. All comparisons below refer to the actual products and fraction sums, with the early public powers cancelled and the late poles rejected.

Bound the event that every such comparison passes but either an early polynomial differs, a late key lies outside the table or the unshifted weighted read differs. If a fixed early comparison is false, acceptance must pass that particular equality for every choice of later messages. If no early polynomial differs, work in each section over the final two draws. A section without a late error has no such event. Is a maximum sufficient here? Give a counterexample if the claimant chooses which early equality fails after seeing the shift. Include the valid-key case, where the cost of incorrect late weights need not grow with the number of tokens.

## Scope

Count the 12 normalization planes in the first attention histogram, all residual stages, padded slots, the triangular rectangle and the full 16-bit lookup domain. Compare width 26 with width 27 without conflating a common tree's size and the degree of any required comparison. Quantify the remaining room at 100 bits. Keep extraction, failure to establish bits or totals, the GKR transitions, all other reductions, transcript security and retries separate. This question concerns ideal uniform draws in a finite experiment.

## Result

[ComparisonRisk.lean](../Akita/ComparisonRisk.lean) proves the maximum bound in F1035, using F0955 for the rational section and F0534 for both ways of extending the sample space. F1031 supplies the uniform marginal for a field vector even with arbitrary unused coins. F1036 gives the adaptive counterexample. See the [axiom report](../../bench/akita-opening-chain/results/comparison-risk/axioms.log).

The [event sizes](../../bench/akita-opening-chain/results/comparison-risk/events.csv) use F1037 and F1038. At T = 1,024 the largest scalar degree is 254,803,968. Each of the other three attention blocks has degree 242,221,056. The residual degree is 239,075,328. The high slots contribute at most 33,554,432. The late term is at most 234,946,560 and drops to 65,536 conditional on membership. The same figures apply to the two tree depths since the individual products still have their own comparisons. Multiplying the four scalar polynomials into one before comparing would give degree 981,467,136. With q = (2⁶⁴ − 59)², the retained comparisons leave 13,631,487 field units under q/2¹⁰⁰. This slack has not been shown to pay for every other event.

The fixed early hypotheses are substantive. The exponent panels must be bits with the checked mass before applying F0888. The nonzero shifts permit the cancellation in F1033. The source of the public high histogram uses an ordinary product without dummy factors. The code locations are [counts](../../bench/akita-opening-chain/research/qwen-fold/counts.inc), [high slots](../../bench/akita-opening-chain/research/qwen-fold/slots.inc), [attention](../../bench/akita-opening-chain/research/qwen-fold/qa.rs), [the residual](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) and [the late table](../../bench/akita-opening-chain/research/qwen-fold/late.inc). The projection from tree transcripts to genuine products is outside this theorem.
