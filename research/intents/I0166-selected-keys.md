---
id: I0166
from: [I0001, I0062, I0073, I0144, I0145, I0148, I0149, I0150, I0156, I0157, I0158, I0163, I0165, F0069, F0690, F0693, F0701, F0702, F0703, F0704, F0705, F0757, F0853, F0854, O0014, O0020, O0021, O0027]
keywords: [causal attention, winning index, maximum score, diagonal swap, Shout, address bits, scatter add, read-only memory, Akita, sumcheck]
---

# Can one address check remove the public winning keys of every attention head?

In the [mirrored triangle](I0149-causal-reads.md), a high row of the [shared attention proof](I0150-shared-attention.md) exchanges its maximum with the diagonal. The public index enters three places. It selects the reference score, corrects the swapped value read and restores the omitted contribution at exp(0). Removing only the first use leaves the whole list public. The grouped proof sends 28·16·T unsigned positions, including padding. This costs 917,504 bytes at T=1,024. It is independent of the public normalization labels addressed by [I0165](I0165-norm-rows.md).

Use [FlashProve §11.3 groups 7 and 8](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L766-L786) for the connection of the maximum score to the key read and the index bits. Use the separation of key and query in [Shout](https://www.microsoft.com/en-us/research/publication/twist-and-shout-faster-memory-checking-arguments-via-one-hot/) and [Jolt's read-checking sumcheck](https://jolt.a16zcrypto.com/how/architecture/instruction_execution.html). Here the table contains two distinct projections of private data, and each row can move its diagonal. The read weights depend on two earlier sumchecks.

## One formula for the three reads

For each of the 448 heads, K and V denote the scalar projections of the shared key and value along their respective channel vectors. Use B and C for the two reversed key equality vectors from the gap and fraction proofs. Each has its own point. Let p be the maximizing key for row i, with p ≤ i. Subtract the original triangular scans, which are public linear forms on K and V. The remaining term for this row is

    Rᵢ Kₚ + Sᵢ Bₚ (Kₚ − Kᵢ) + Wᵢ Vₚ + Tᵢ Cₚ (Vᵢ − Vₚ).

R is the weighted row mass for the score. S and T are the high-row factors of the two scans with their own mixing weights. W is the high-row slack coefficient times exp(0). S, T and W vanish in the lower half. The two difference terms vanish at p=i. No equality flag is needed. The choice among tied maxima remains immaterial.

## Two sumchecks

Let [f]ⱼ denote the scatter sum over rows selecting key j. Fix the single claimed total after both earlier queries and before sampling the key challenge. The first sumcheck is over heads and keys. Use six scatters with ordinary multilinear extensions and a cubic product.

    K [R] + B (K [S] − [SK]) + V [W] + C ([TV] − V [T])

At the terminal point (a,b), send the two scalar evaluations k,v of K,V. The public reversed equality tables evaluate to u,w there. The remaining scalar is a sum over heads h and query rows i.

    eq(a,h) eq(b,p) (k Rᵢ + u Sᵢ (k − Kᵢ) + v Wᵢ + w Tᵢ (Vᵢ − v))

Distribute eq(a,h) into the four known coefficient tables on the Boolean domain before extending them. Factor eq(b,p) through the address bits. Mix bitness, absence of a first higher differing bit and zero addresses on padding into the query sumcheck using fresh random coefficients and a fresh equality point. Each bit is multilinear. On any one sumcheck variable the degree bound is log₂ T + 2. The order predicate uses the row bits themselves, so at most one position bit varies on a given round. This avoids committing a dense one-hot table.

Return all four K,V terminal evaluations to the original attention proof with fresh coefficients. Send the final address-bit evaluations through the same state reduction as the [normalization rows](I0165-norm-rows.md). Use 512 head slots and pair two address bits per 1,024-wide polynomial. The longest current height needs five more planes. The state challenge must depend on the complete attention reduction. Test incorrect addresses with newly generated claims as well as modified packets.

## Decision test

Include scatter formation, the query product, both projections, witness retention, catalog sizes and the new opening payload. Count raw and compressed traffic. Preserve a single QA opening, the original score and lookup semantics, distinct weights for each read, causal eligibility, empty slots and ties. Omitting the public index list has no implication for hiding under an unmasked PCS. The address and query domains both have O(heads·T) cells. The existing quotient arrays still require quadratic work.

## Result

[The 18 propositions](../Akita/SelectedKeys.lean) include the scatter identity, index validity, degree of the joint query, paired bit slots and the conditional risk of that batching. [The full Q10 experiment](../../bench/akita-opening-chain/research/causal/README.md#check-committed-winning-keys) keeps the four Akita commitment groups. The state group has 182, 183 or 184 polynomials according to height. The [eight replays](../../bench/akita-opening-chain/results/selected-keys/portable.csv) accept every predicted position in their requests. [O0030](../observations/O0030-selected-keys.md) compares the proof and verifier costs.

The [rejection summary](../../bench/akita-opening-chain/results/selected-keys/replay.log) includes 124 changes in this format and 563 changes in earlier formats. Four separate tests build fresh messages from inconsistent bits. Neither check is a proof of the complete noninteractive protocol. The selected proof still sends high-word lists and all the range histograms. The latter motivate [I0167](I0167-multiplicities.md).
