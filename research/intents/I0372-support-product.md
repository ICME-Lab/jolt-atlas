---
id: I0372
from: [I0001, I0167, I0256, I0266, I0367, I0368, I0369, I0371, F2531, F2532, F2533, F2534, F2535, F2542, F2543, F2544, F2556, F2560, E02686, E02700, E02701]
keywords: [support inclusion, positive powers, Plookup, MidenVM, product argument, frequency classes, permutation, Akita]
---

# Can one bag identity verify both the permutation and the occurrences?

Yes if the slot bound counts distinct public tuples. Start from the [frequency classes](I0367-frequency-classes.md). Deduplicate the public dictionary to a set D of M rows. Place exactly M physical rows in classes Bⱼ, including j=0. Bind all row coordinates and the public frequency spectrum before the draws. Check Σ|Bⱼ|=M and Σ j |Bⱼ|=N over the integers. No full permutation check is needed if both sides include the extra copies.

Write K for the bag of N query rows. Use one multiset identity

    Σⱼ (j+1) Bⱼ = D + K.

Every row of D must occur on the left. There are M distinct such rows and at most M positions on the left before expansion. All the positions are therefore consumed exactly once. Subtract one ordinary copy of D from both multisets to recover the [two original identities](I0368-tuple-classes.md). Conversely a true lookup permits arranging the public rows by their exact counts, including zero counts. No adjacency condition, sort check or integer digit proof is required.

## Conditions that matter

Repeated dictionary entries invalidate this argument if their copies are counted as distinct slots. For D=[0,0] and K=[1], use a single zero in class one and a single one in class zero. Both sizes and the complete product agree, including as formal polynomials. The query is invalid. Deduplicate whole rows first. If a distinction between two roles matters to validity, include a role label in the row. Dummy padding beyond M must be a known unit. A spare variable position would change the support bound.

Per trial use a fresh vector for all tuple tags and the shift. Check ∏ⱼ P(Bⱼ)^(j+1)=P(D)P(K). If either original identity is false the two-trial error is bounded by (M+N)²/Q² over a field of size Q. There is no division, including on a zero factor. Relative to two separate tests this trades a degree increase for removing the ordinary permutation root and its read. This is a fixed-prefix bound. Charge all later reductions, challenge ordering, application lifting, commitment and conversion separately.

Use the [aligned runs](I0371-aligned-runs.md) with j+1 instead of j, including the zero class. They occupy M+N active leaves. Appending D to the real input in existing empty space allows both products to use that same depth. At a power-of-two cliff consider a separate public product or a combined layout across roles. Either method must account for how the verifier gets the correct public contribution. In particular, a value supplied without a check would make the relation vacuous.

## Related constructions

[Haböck §4.3](https://opencryptology.org/2022/1530/versions/20260915T052847Z.pdf#page=16) discusses the bounded-multiplicity variant of Plookup used by MidenVM. It uses runs of the sorted union, private bits for one less than the run length, and factors linking adjacent runs. [Celer §3](https://opencryptology.org/2026/1453/text) groups table factors by exponent digit. Here the public class lengths determine all exponents, each public row gets one physical slot and the equality of supports enforces the permutation. The distribution of counts leaks. This question does not address its concealment.

See [F2565–F2570](../Akita/SupportProduct.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/support-product/axioms.log).
