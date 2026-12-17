---
id: I0440
from: [I0001, I0152, I0154, I0164, I0201, I0216, I0289, I0432, I0434, I0437, F2011, F2975, F2979, F2981, F2982, O0166, E03053, E03078, E03080]
keywords: [mixed poles, finite differences, gap cache, small digits, fraction tree, number of multiplications, communication]
---

# What can a 17-bit gap buy in the mixed-pole circuit?

The [direct ledger](I0437-mixed-poles.md) slightly disfavors the single mixed rational sum. For a public attention [experiment](../observations/O0166-sink-proof.md), each gap has just 17 bits. The general rule here only needs a small honest alphabet. A dishonest occurrence outside the alphabet still has to face the complete verifier with the true terminal gap. No commitment or trusted claim about a cache is needed.

## Two tables

Draw the poles a,b and mixed center c after binding the late frequency commitment. For an honest gap g, write the numerator and denominator as N=(c−g)μ and D=(a−g)(b−g). Form D(0)=ab and ΔD(0)=1−a−b. Repeatedly add the current difference and increase that difference by two. [F2996](../Akita/PoleCache.lean) verifies the recurrence. After sending the final fraction siblings and drawing the projection ρ, set R(0)=ρ(a+b−c) and R(g+1)=R(g)−ρ. F2997 verifies this recurrence. The final product uses operands c−g and μ+R(g). Use the [same correction and affine recovery](I0437-mixed-poles.md) for occupied and unoccupied leaves. Pole exclusion and a nonzero root denominator remain necessary.

With 16 bytes per extension value a full table has 2 MiB. Alternatively use g=l+512h and

    D(g) = D(l) + D(512h) − D(0) + 1024lh
    R(g) = R(l) − (512ρ)h.

F2998–F2999 give the identities and the 27-bit bound on the cross term. Each split table needs 512+256 extension values, 12 KiB. High entries can use second difference 2·512² and first difference 512²−512(a+b). The offset uses first difference −512ρ. The cross term is one integer multiplication followed by a shift. A full cache uses fewer reads, a split cache less storage. The same kernel works for any choice of probability units for which the reading formula and alphabet are unchanged.

## Separate counts

Under [I0289](I0289-projected-fractions.md) use n=4m leaves. The materialized paired control charges 6(n−1)+19m−9 extension products for the differing steps. Retain one product per leaf for N in the cached variant. Charge 3(n−1)+n+4(n/2)+6(n/2−1)+2 including the two seeds even if D is reused. F3000 gives savings 7m−8, positive from n=8. This excludes block corrections, equality weights, inversions, small integer products and all memory traffic. A concrete implementation may perform the projections inside each term and use a different ledger. Reusing D across blocks also changes the actual cost.

Instead of a mixed root and two children, send just the two fraction children. The verifier merges them, checks the root denominator and uses the root ratio. Bind both before projecting the first fraction level. The paired control uses four field elements for its two separate roots. From there both use 2d−1+4 elements at depths d from 1 through b−1 on blocks of 2ᵇ leaves. The paired control adds a final fraction descent at depth b−1. The mixed control adds a product descent at depth b with two terminal operands. F3001 gives the same 16(b²+4b+2) bytes per block for b≥2 on either route. Table and PCS work are separate. Equal length of the sumcheck does not equalize the conditional risk. The fixed bad histogram bound gains 1/q from mixing.

Check the three policies on identical inputs. The two cached variants should be byte-for-byte interchangeable. Keep domain separation for the original two-pole construction. Record construction of the caches, warm proof time, peak memory, reader time and actual wire bytes. A lower product count may lose once indexing, table generation and conversion are included.

[Lean proofs](../Akita/PoleCache.lean) and [axioms](../../bench/akita-opening-chain/results/pole-cache/axioms.log).

[O0251](../observations/O0251-probe-cost.md) now gives a measured uncached baseline for the independent mixture. The virtual signed raw keys need a separate support analysis before a dense key cache is attractive.
