---
id: I0181
from: [I0001, I0098, I0107, I0123, I0130, I0145, I0150, I0156, I0159, I0167, I0169, I0172, I0175, I0179, I0180, F0534, F0667, F0787, F0952, F0976, F1026, F1029, F1032, F1048, F1050, F1053, F1054, F1055, F1056]
keywords: [chunked LogUp, long context, paired slacks, common denominator, table projection, soundness, sumcheck, Akita]
---

# Can one weighted table proof keep the maximum local error when the number of lookups grows quadratically?

[Sable §7.3, Lemma 7.2](https://arxiv.org/pdf/2611.14083#page=24) divides static lookups into chunks before the pole challenge. It combines their root sums randomly and proves one GKR over the table. [zk-Sable](https://arxiv.org/pdf/2612.01392#page=37) distinguishes a false fraction claim from a failed chunk combination. Use this method directly. Here we must also bind the unweighted sum of the exponential reads. Our coefficients are the paired slacks of [I0180](I0180-slack-weights.md) and the late table depends on the preceding range reductions. The fp64 characteristic is not the first limiting factor here. The pole count approaches the target error budget much sooner.

## Conditions for combining

Partition the input occurrences before seeing any of the range points. Within chunk j let Cⱼₐ be its claimed sum of live coefficients at key a. All columns and the scalar E are fixed before the common z and μ. Expose the true fractional roots at those coins, rejecting poles. Form the adjusted value Sⱼ by dividing the root numerator by its denominator and subtracting μPⱼ/z for the known number Pⱼ of padded occurrences. Empty chunks at unused addresses have Sⱼ = 0. Draw a k-coordinate high point g after all the roots. With γⱼ = eq(g,j), prove just

    Σⱼ γⱼ Sⱼ = Σₐ (Σⱼ γⱼ Cⱼₐ)/(z−a).

Do not rescale a raw numerator alone when the denominators of the input roots differ. Do not replace the right-hand commitment by a sum chosen after g. Every Cⱼ must be bound already. Use F0976 in place of independent weights to charge k field units for combining.

If an invalid key exists, choose one fixed offending chunk before any draws and apply F1054. Otherwise a wrong exponential sum forces a wrong contribution in some chunk. That chunk can depend on the whole prefix through the late claim, but must be chosen before z and μ. This uses the conditional F1053. Count the maximum pole bound, not an assumed independence of individual comparisons. Zero-padding chunks with arbitrary committed entries are subject to the same test. Keep the failure of a GKR to establish a genuine evaluation separate.

## One terminal point

Let x be the table leaf address and N the numerator at x from the single fraction tree. After binding both E and N, sample r. Check

    E + rN = Σⱼ,ₐ Cⱼₐ ( e(a) + r γⱼ eq(x,a) ).

For the first 16 rounds keep only the unweighted and γ-weighted sums over chunks. After the low address y is bound, read the original short limbs there and finish the remaining k rounds over j. The final point uses y followed by the new k coordinates, independently of g. Pack each of the eight signed-limb polynomials along this high axis. Count the second pass over short limbs, 2k extra field elements for the rounds and the commitment to 2ᵏ tables. The eight terminal values do not grow with the chunk count. The earlier projection onto γ loses the unweighted read in general.

Separate the lookup-only cost at hypothetical larger heights from the other problems of longer requests, including 16-bit rounding slacks, gap bounds, residual histograms, integer overflow, fixed-height kernels and catalog capacity. Include a control for incorrect challenge order and for cancellation between blocks. No equivalence to a working long-context inference proof follows from these identities.

## Conditional result

[ChunkedResidues.lean](../Akita/ChunkedResidues.lean) proves the common-denominator and two-read rearrangements in F1059 and F1060, with two failure examples in F1061 and F1062. F1063 through F1069 bound the ideal comparison by max(a, M+8+b+k), where a is the early degree cap, M bounds the live address width and b bounds the largest local pole count. The input fractions, table evaluation and earlier products in that statement are genuine. No failure probability of their reductions is included. See [the checked axioms](../../bench/akita-opening-chain/results/chunked-residues/axioms.log).

With M ≤ 20 and heights 1,024 × 2ⁱ, using k = 2i keeps the lookup count per chunk at 234,881,024. The [cost calculation](../../bench/akita-opening-chain/research/causal/chunk_cost.py) and [table](../../bench/akita-opening-chain/results/chunked-residues/scaling.csv) distinguish a lower bound on the number of chunks from the dyadic count actually priced. At height 16,384 the eight planes cost 256 MiB and the terminal high rounds and outputs cost 384 bytes. The 60,129,542,144 original keys remain. The scalar histogram column is a lower bound using all the available comparison units and the old factor count. It does not account for extensions to the slack format.
