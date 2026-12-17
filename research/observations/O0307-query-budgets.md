---
id: O0307
from: [I0599, I0603, F4034, F4035, F4036, F4037, F4038, F4039, F4040, F4041, F4042, O0305, E04258, E04259, E04260, E04261, E04262]
keywords: [query budget, independent vectors, adaptive repetition, soundness, native extraction, prefix closure]
---

# Sensitivity to the price of a fresh logical challenge

The following is a design calculation for the [strict application](../intents/I0599-composed-soundness.md). No end-to-end bit level follows for today's executable. The [measurement code](../../bench/akita-opening-chain/research/qwen3-soundness/README.md) uses the [frozen reader](O0305-reader-schedule.md). The [conditional counting lemmas](../Akita/TwoOwners.lean) do not identify its events with events of a random oracle.

## Group only what is fixed

Price a run of successive draws with no intervening prover bytes against the first challenge of that run. The owner is the first fresh query responsible for those random coordinates. For this accounting to work, the relevant discrepancy has to be fixed before the corresponding random answer. An ideal experiment may sample the entire run eagerly, including independent bulk coordinates and subsequent empty moves. To transfer the calculation one needs a prefix-consistent simulator and a way to assign real attempts to it. Replays within a lane can reuse their original owner. Guessing a descendant state or finding an alternative digest path needs a separate charge. A missing digest at a seal can be selected at the parent before looking for a later matching answer (F4040).

For b time bits and k score bits, the [56 dimension and height pairs](../../bench/akita-opening-chain/results/qwen3-soundness/owner-prices.csv) include every b from 4 to 10 and k from 0 to b. At full length and k > 0 the most expensive run has the last quadratic score round, an affine terminal merge and a (b+11)-unit update. The total is 24. At k = 0 one more unit is present because the preceding range child and terminal tags and the first score mix belong to that same run. One must price all of these together. Merely taking the largest individual polynomial degree misses that join.

An alternative uses independent entries instead of equality vectors for the last hidden channel, the update time and the update channel. The subsequent matrix reductions use these coefficients linearly. F4034–F4036 give prices 2 and 3 for the two random projections, including the stage tag. Zero out the inactive times. Keep all other multilinear points. The [largest run](../../bench/akita-opening-chain/results/qwen3-soundness/owner-classes.csv) is then the 10-unit high restriction. The full 1,024-target case has 5,750 groups. The modeled number of application XOF calls grows from 261,819 to 262,197, excluding the lead hash and Akita. For 1,001 targets subtract two calls in either profile. This change targets the peak price. Summing the whole schedule gains very little.

## Conditional sensitivity

All exponents in this section are residual bounds at a stated query budget. Use the [work-factor comparison](O0312-work-factor.md) for the engineering target.

Fix q = (2⁶⁴ − 59)². Let n be an upper bound on all fresh charged owners, including verifier completions. Suppose each fresh trial costs at most d/q on every history cell, and earlier hits are observable in that history. For a false claim, assume acceptance requires either a shared failure or two distinct hits. F4037–F4039 give an upper bound of n(n−1)d²/(2q²) plus the shared probability. The histories may interleave arbitrarily. Reusing a single transcript twice fails the distinctness hypothesis.

For a numerical stress test allocate at most 20n²/q² to all shared errors and add 2²⁰ possible completion calls. Both allocations are illustrative. The table reports minus log₂ of the resulting upper bounds. The [scenario file](../../bench/akita-opening-chain/results/qwen3-soundness/query-scenarios.csv) also gives the price if there is a further once-only n/2¹²⁸ term.

| Classical queries before completion | d | One hit plus shared | Two hits plus shared | Two plus shared and once-only |
|---|---:|---:|---:|---:|
| 2²⁴ | 24 | 99.33 | 199.56 | 103.91 |
| 2²⁴ | 10 | 100.59 | 201.70 | 103.91 |
| 2⁶⁴ | 24 | 59.42 | 119.73 | 64.00 |
| 2⁶⁴ | 10 | 60.68 | 121.87 | 64.00 |

F4041 and F4042 check the comparison at the higher budget and give a conditional 121-bit result. The last column explains why establishing the premise for the native openings matters more than optimizing the application constant.

## Limits

The [fold products](../../bench/akita-opening-chain/results/qwen3-soundness/fold-products.csv) report the product of (1+W) over the actual fold weights for each native plan. This would count nodes in one possible branching calculation. An extraction theorem must establish the actual number of reached addresses, provenance of a common candidate, total query and solver costs, and the probability of failure there. These products are neither measured extraction times nor automatic losses in bits. The [pinned security status](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/intro.md#security-status) only supports a local classical price at this interface. Its lattice cost estimates do not bound all these errors. A concrete shared allowance, the independent online charge for both lanes including their native sessions, and full semantic coverage of the reader remain open.
