---
id: I0133
from: [I0001, I0085, I0099, I0115, I0119, I0127, I0129, I0130, I0131, I0132, F0499, F0501, F0545, F0546, F0550, F0551]
keywords: [vocabulary projection, greedy decoding, norm buckets, representative assignment, integer upper bound, weight opening, Qwen3-0.6B]
---

# Can a later prediction represent an earlier one and reduce vocabulary checks without transmitting any upper bounds?

Use the bidirectional assignment from [I0132](I0132-head-metric.md) in the integer inference proof. All output IDs for the request are known. For Qwen3 with tied input and vocabulary matrices, directly compare the actual inner products at each prediction for the set S of rows already present as inputs. Fall back to the existing [I0127](I0127-long-reply.md) proof if the final ID lies outside S or too few predictions can be grouped. Both paths must establish all 1,001 winners and the tie rule.

## Deriving the upper bounds

Divide unknown weights into 10 buckets with registered norm bounds in multiples of 128. Let M be the bucket's norm bound. Fix the bucket index of vocabulary row i among the model constants at registration. For each representative, first impose a strict upper bound on scores outside S that rules out even a rounding tie at its own position. Set Tⱼ=1024 zⱼ−513. This auxiliary condition may prevent a proof when the winner would have won a tie.

Include the assignment of target i to representative j in the public intermediates and bind it before the first challenge. Each representative points to itself and each other target points directly to a representative. Use p=1024. Both parties compute the same nonnegative integer h deterministically from two public vectors. For positive h, use

    Lᵢⱼ = Σₖ (p xᵢₖ − h xⱼₖ)²
    Uⱼ(M) = min(Tⱼ, minᵢ floor((p Tᵢ − ceil(√(M² Lᵢⱼ))) / h))

For h=0, require M² Lᵢⱼ ≤ (p Tᵢ)² and Tᵢ≥0. The first experiment excludes assignments with h=0. Rounding the upper bound down and the square root up removes any need to trust or transmit U. Even if the prover uses a different assignment algorithm, the verifier need only check each reference once.

## Preserving a common weight check

For each unknown row k, constrain Uⱼ(Mₖ)−⟨Wₖ,xⱼ⟩ with 9 digits per representative. For rows in S, substitute the directly computed product for U. The difference for a known row is zero. All candidates thus share the weights on the left, and column reduction needs just one input Σⱼ bⱼ xⱼ. Here bⱼ is the challenge attached to the original causal position. There is no need to prune candidates and open them at different points. Summing bucket coefficients per tile first also avoids a field computation over all candidates times all positions on the public right side. The original embedding check still establishes the input rows.

When assignment follows computation of every candidate product, count that work, peak storage for retained scores, assignment search and direct inner products for known rows. Savings in digit packing and commitment alone cannot establish an overall speedup.

## Results for the registered Qwen3-0.6B

The [Lean proofs for the bounds](../Akita/HeadThreshold.lean) establish the greatest integer upper bound for a positive denominator, substitution of known rows and summation of bucket coefficients in advance. F0562 gives a counterexample if assignments may consist entirely of cycles. Set both inputs and the weight to 1 and the upper bound to 0. The transfer condition between equal inputs holds, yet the actual inner product is 1. Each representative needs its own check.

Use the same 24 inputs and subsequent 1,001 outputs as [I0127](I0127-long-reply.md). The upstream planner accepted a [plan](../../bench/akita-opening-chain/results/qwen3-fold/cover-plan.csv) with two groups. With 132 D tables and 114 H tables, D fits up to 714 representatives. The norm bucket indices add 151,936 B to registration. The fixed weight commitment is unchanged. A separate registration hash binds the bucket indices and new plan.

The [exhaustive comparison](../../bench/akita-opening-chain/results/qwen3-fold/cover-checks.log) found 693 representatives and 308 transfers, including 85 from later positions. The largest group had 5 positions including its representative. Reconstructing the original integer scores for all 152,087,936 candidates allowed checks of the direct comparisons for known rows, every representative difference and all original outputs. The maximum difference of 67,222,509 fits the existing 9 digits. This is one observation on a repetitive request.

| Item | I0127 | This assignment |
|---|---:|---:|
| Representative–vocabulary pairs | 152,087,936 | 105,291,648 |
| Storage for 3-bit digits in B | 1,698,693,120 | 1,547,698,176 |
| Extension field elements reused for opening | 105,984 | 99,840 |
| Digit commitments in B | 256 | 256 |
| Reduction in B | 123,104 | 122,720 |
| Akita batch opening in B | 75,216 | 75,259 |
| Public intermediates in B | 356,594,416 | 356,592,414 |
| Total per request in B | 356,792,992 | 356,790,649 |

The [reduction observed at the verifier](../../bench/akita-opening-chain/results/qwen3-fold/cover-events.csv) requests challenges 40 times and receives 9,671 extension field elements in total. Recomputing raw winner scores eliminates 1,001 extra coefficients. There are also 24 fewer tables. The change in extension field elements sent at the end of the reduction alone saves 384 B. The opening grows slightly. The public intermediates simply replace 4,004 B of raw values with 2,002 B of assignments.

The independent verifier ran without a GPU and accepted the 8 files including the assignment. It rejected swapped columns and changed points in both groups. In addition to 25 verification-time mutations, tests that recommitted from the digits rejected a false final ID, a cycle and a 1-bit difference in each of an unknown and a known row. Proof validity also depends on correct registration and soundness of the original reduction and opening. The Lean proofs for the bound alone do not establish security of Fiat–Shamir or Akita as a whole.

The [public example](../../bench/akita-opening-chain/results/qwen3-fold/cover.tar.xz) omits the shared part of the large intermediates. The [replay procedure](../../bench/akita-opening-chain/research/qwen-fold/README.md) regenerates it and checks the original SHA-256. The compressed distribution size is a separate quantity from proof communication.

[I0129 compares four methods](I0129-trace.md). Choosing assignments from all scores brought direct generation from 34.845 seconds and 4.162 GB to 33.350 seconds and 3.921 GB.
