---
id: I0500
from: [I0001, I0147, I0161, I0192, I0268, I0432, I0471, I0491, I0492, I0497, F0672, F1749, F3230, F3337, F3339, F3340, F3341, F3342, O0188, O0203, O0204, E03349, E03351, E03539, E03540, E03541]
keywords: [canonical signed word, block energy, moment bounds, unsigned histogram, adaptive partition, RMSNorm, sparse high offset, quadratic sumcheck]
---

# Can a loose filter still prove a canonical split for the small-prime normalizer?

The [single-remainder rule](I0471-small-norm.md) applies one coefficient to the low part L and rounds a separate offset for 65536H. Even at fixed X=L+65536H, varying H can change the output. The [loose low bound](I0492-low-energy.md) suffices for the old normalization because every use consumes the recomposed X. Its two sparse guards by themselves leave this new split ambiguous. Use the low second moment to certify multiple canonical digits at once.

## A group test

Obtain an integer representative |L|≤4·31473663 with a [short projection](I0491-short-rectangle.md), an independent arithmetic bound or direct checks. For a group G of at most 1024 such entries set

    c(L)=L(L+1),     U=Σᵢ∈G c(Lᵢ).
    U=a+16383b,      0≤a,b<65536.

For an integer, c is nonnegative, at most 2³⁰−32768 on [−32768,32767] and at least 2³⁰+32768 outside it. The range image is exactly [0,2³⁰−16384]. This includes every valid singleton. The preliminary bound gives

    0≤U≤1024·125894652·125894653 < 2⁶⁴−59.

Thus the equality checked in the field lifts to the integers. Each term individually belongs to the required interval, so H=floor((X+32768)/65536). In particular this is an exact test even for −32768. A simpler square-only control uses the same cap with L². A −32768 there needs a direct signed check.

[F3382–F3388](../Akita/GroupEnergy.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/group-energy/axioms.log) establish the polynomial bounds, the image and singleton properties, field lift, per-entry conclusion, energy identity and unique split. The premise that a short representative exists is essential. Without a bound, large representatives in a sum may cancel modulo the field.

## Partitions and transcript

Fix X and its directory before any filter draw. Bind the choice of direct checks, partition and b words prior to the corresponding fresh range and energy challenges. When a filter fails, cover that plane directly and account for any data already sent. Require disjoint groups and direct positions covering the full row. Check the public high bounds too. Use one additional signed word b−32768 per group and derive a virtually. All low words remain in the initial source.

- In a dyadic tree of 1024 channels split only when U exceeds the cap. At size two use direct checks for both. The greedy choice minimizes occurrences on this hierarchy because any refinement of an accepted group costs at least two.
- For general contiguous intervals a direct site costs one, a group costs two. The optimum cost of a suffix is nonincreasing as its starting position advances. Restricting a cover after deleting its first site never costs more. At each site compare a direct check with the longest valid group of size at least three followed by the respective optimal suffix. A shorter group cannot improve on the latter. These rules optimize occurrence counts. Directory length and physical proof time can favor different partitions.

At a terminal direction p on a, the quadratic term is Σᵢ p_{G(i)}c(Lᵢ) over grouped positions, and the other term is −16383⟨p,b⟩. Combine the quadratic with the original energy test before folding. Alternatively reconstruct a complete low energy by summing all c values including direct sites and subtracting ΣᵢLᵢ, then use the same sparse high correction as F3342. The public partition determines how the coefficients enter the terminal contraction. On contiguous intervals the verifier can sum a channel direction over each interval with a prefix array. Include the index, weight and b openings and any padded planes. Sending the moments openly changes both disclosure and costs.

## Decision

The [fixed-state replay](../observations/O0211-group-energy.md) finds many admissible groups, in exchange for extra words and signed projection work. The plain square version gives essentially the same counts and can remove the linear correction. The next bottleneck is obtaining a cheap preliminary bound, especially if a previous update already certifies a bounded integer. Test the whole arithmetic trajectory, then compare proof time on identical requests.
