---
id: I0497
from: [I0001, I0110, I0147, I0175, I0286, I0334, I0358, I0368, I0442, I0480, I0493, I0495, I0496, F0058, F0344, F1967, F2473, F2544, F3350, F3362, F3363, F3364, F3365, F3366, F3367, F3368, F3369, O0205, O0207, O0208, E03528, E03529, E03530, E03531]
keywords: [24-bit rounding, reflection, type sharing, range packing, three word image, dyadic partition, single late histogram]
---

# Can a small set of types fill every hole without an escape digit?

For [the original 24-bit pair](I0496-short-pair.md) swapping alone cannot cover many holes. Keep the two original quotients and the same three range words x,y,z in [0,65536). Change the joint representation by a choice among 2048 types. Bind the choice and y before any range challenges. For a swap bit o let r,t be the two remainders after the optional interchange. Choose bits a,s and a byte c.

    r = x + 255y + 255a
    t = y + s(65535−2y) + 255z + c

Each coordinate lies in [0,2²⁴), since 256·65535+255=2²⁴−1. The words x and z can be virtual. For a field input with a known integer representative of magnitude at most 2⁵⁴, e.g. a bounded state normalization remainder, these equations lift. For the [Gaussian inverse](I0493-rotary-rectangle.md), instead take the integer words on the right to define the two canonical remainders. Substitute these into the field rotation and apply F3349 under its own bounds. The representation need not be unique.

## Completeness

First take distances u,v to the nearer endpoint of [0,2²⁴−1] in increasing order. Thus 0≤u≤v<2²³. Put y=floor(u/255), x=u mod 255, z=floor((v−y)/255), c=(v−y) mod 255 with a=s=0. These are in range since y≤u and v/255<65536. To reflect the first coordinate complement x,y and toggle a,s. To reflect the second complement z, toggle s and replace c by 255−c. Restore the ordering. [F3370–F3374](../Akita/PairTypes.lean) and the [axiom check](../../bench/akita-opening-chain/results/pair-types/axioms.log) cover all 2⁴⁸ ordered input pairs.

## Share types

For a public block, intersect its allowed sets. Split into equal halves only when the intersection is empty. A singleton always admits a type. Thus the result minimizes the number of blocks for this fixed binary hierarchy. Smaller leaves might still decrease an encoded byte count. The [mask study](I0495-mean-patterns.md) used only forced bits. Here equivalence of all common types requires checking the whole intersection.

For a given order, a and s the feasible y form an interval before considering t. Reflect that interval according to s, obtaining [l,h]. The possible c are [t−h−255z,t−l−255z] intersected with [0,255] for z from 0 through 65535. When h−l≥254 these intervals have no holes. An ordinary coordinate at distance at least 65536+255 from either endpoint in both dimensions admits every type. Indeed the y interval for the first coordinate has at least 257 integers. For any c the second coordinate allows the entire word before its single residue test modulo 255. Check the selected reconstruction even on such sites.

## Projection

With fixed directions p on x and q on 255z, let R,T be the original remainders in input order. By F3375 the entire block contributes

    Σ [p(R−255y)+q(T−y)]
    + o Σ (p−q)(T−R) + s Σ q(2y−65535) − 255a Σ p − c Σ q.

Consider three descriptions on the same public partition.

1. Public types change the weights on R,T,y. Include the cost of any new projections when these weights are not separable.
2. Four early scalars o,s,a,c. Check each scalar and its complement with one ordinary range alphabet by F2473 or the analogous byte sum. This takes eight checks per block. The two nonconstant products still require authentication. A tagged tuple via I0368 is another cost point.
3. One early word indexing the type. Use four public functions and the displayed block weights plus a unit in [I0286](I0286-affine-lookup.md). Bind all totals before projecting the columns and checking two poles against one late histogram. Count one weighted occurrence per block, the additional reductions producing these block weights and all reads.

[O0209](../observations/O0209-pair-types.md) compares logical positions. The whole problem includes signed Akita schedules, the common range count product, opening points, communication, verification and any privacy requirement. A reduction in early words may be offset by more range work.

[Five types](I0538-five-strips.md) suffice even for an asymmetric rectangle. At 24 bits the resulting [sparse list](../observations/O0247-five-strips.md) costs more than the 2048-type tree on the recorded inputs. Retain both controls for a shared-terminal comparison.
