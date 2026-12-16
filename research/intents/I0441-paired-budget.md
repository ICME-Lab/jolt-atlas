---
id: I0441
from: [I0001, I0406, I0432, I0438, O0161, O0163, O0168, E03049, E03050, E03085, E03090, E03092, E03093]
keywords: [inference quality, noninferiority, exact paired tests, Bernstein coefficients, token budget, ordered testing, proof cost, correct answers]
---

# How far can a total input ceiling fall at a fixed paired quality margin?

[Token-budget-aware reasoning](https://aclanthology.org/2025.findings-acl.1274/) motivates a separate question about total work. Keep the quantization, prompt, sampling and original 512-token generation ceiling fixed. For a new maximum m on the number of logits inputs, stop when this maximum would be exceeded. If a response would need more inputs, count all m inputs and credit no answer. Count an actual stop at input m normally. When the prompt length is at most m this is the same as a maximum of m−prompt+1 generated tokens. With a causal inference function, fixed seed per positional draw and no budget-conditioned prompt, the executions agree through the earlier stop. A sampler that changes with a requested limit would need new generations.

The comparison is to the original BF16 reference at its original horizon. Keep eligibility and all attempts from [the paired protocol](../events.md) including penalties for the stated 17-bit address failures. An early cutoff before a later address failure still scores zero. Both the budget and the quantizer affect the comparison. Separately retain the primary full-horizon analysis of [I0432](I0432-quality-time.md).

## A finite paired test

Let p be the probability of winning against the reference (candidate correct, reference wrong) and q that of losing. Correctness includes every specified requirement. At drop δ test p−q≤−δ. Write W and L for the wins and losses over n independent identically distributed problems, with all draws for one problem paired. At fixed k=W+L, reject when W reaches a fixed threshold depending only on k. [Paired rejection-region enumeration](https://pubmed.ncbi.nlm.nih.gov/11782062/) motivates calibrating the test on the actual finite distribution.

For d=p+q, the largest rejection probability under this null at fixed d is at p=(d−δ)/2, q=(d+δ)/2 by F3002–F3003. Here δ≤d≤1. At 0≤δ<1 put t=(d−δ)/(1−δ). The boundary distribution is the mixture of

- A with weight 1−t, loss probability δ and tie probability 1−δ.
- B with weight t, win probability (1−δ)/2 and loss probability (1+δ)/2.

This uses only the signed difference of the two correctness indicators. At a fixed count j of B draws the order is immaterial. Compute the probability with independent X∼Bin(j,(1−δ)/2) and Y∼Bin(n−j,δ), giving W=X and L=j−X+Y. The rejection probability is a Bernstein polynomial in t with these n+1 conditional probabilities as coefficients. Bounding all coefficients by α suffices on the entire interval. The coefficient maximum may strictly exceed the maximum of the polynomial.

[F3004–F3007](../Akita/PairedBudget.lean) justify this conclusion directly by commuting independent draws, linearity and induction. They use the finite repeated-draw expectation and assume the n+1 inequalities. The [integer calculation](../../bench/akita-opening-chain/research/cap-screen/certify.py) checks those inequalities separately. This is a test at a specified margin. A failure supplies no evidence that the actual loss is larger than that margin.

## Several methods, tolerances and caps

For n=1063 and e=100δ in {1,3,5}, precompute c without using model scores. Reject if

    100(W−L) + e n ≥ c √max(107,W+L).

The guard 107 is ceil(n/10) fixed before calibration. It avoids dividing by near-zero disagreement counts. Use the smallest integer c≥260 meeting α=1/360 by the sufficient condition above. The test is a threshold in wins at a fixed disagreement count. No normal approximation enters the comparison.

Use a fixed sequence of caps 700 through 192 descending by one, separately for each of six methods and three tolerances. All prompts fit, and 700 covers even the largest allowed generation here. Stop at the first failed test. A false declaration in this accepted prefix requires rejection of its first true null, by F3008. Thus each sequence spends at most α. A union bound gives 18/360=0.05 across this entire secondary family. This is the fixed-order principle in [Learn then Test](https://arxiv.org/abs/2110.01052) and [risk-controlling prediction sets](https://arxiv.org/abs/2101.02703). Dependence across procedures and thresholds does not affect the union bound. The assumptions within a fixed comparison still matter. A fixed benchmark is not necessarily drawn from the intended deployment distribution.

Within an accepted prefix the cheapest observed policy can differ by cost unit. Include every failed attempt in the total. With b credited answers, declining to spend any more work once b=0 cannot produce useful throughput. The quality guarantee does not protect estimates of costs optimized on the same set. Compare live pairs, padded slots and positions separately. These are not measured proof seconds.

[Lean audit](../../bench/akita-opening-chain/results/paired-budget/axioms.log).
