---
id: I0324
from: [I0172, I0216, I0272, I0286, I0292, I0321, I0322, I0323, F0666, F0954, F1811, F2282, F2289, E02534]
keywords: [marked residue, reciprocal sum, unit weight, histogram, rational lookup, integer lift, maximum, interval decoding]
---

# Can one known residue replace the marker factors and all count bits?

[The product approach](I0322-tagged-products.md) needs a representation of multiplicities as nonnegative integers. Large residual intervals can make binary multiplicities expensive. Instead fix a single arbitrary field value c(x) for each ordinary key using Akita. For the special key u=κM set c(u)=H, the public number of live rows. Keep this key distinct from every ordinary key. For each of two new independent poles z reject zero denominators and require

    Σᵢ 1/(z−kᵢ) = Σₓ∈D c(x)/(z−x).

The alphabet D includes u. Every occurrence has unit weight, including all marks. Set N to the number of occurrences and p to the characteristic. Assume N,H<p.

## Residues and counts

If all residues agree then every real key must belong to D. The missing key would have strictly positive multiplicity below p. The residue at u also forces its exact integer multiplicity to be H. Use [the anchored argument](I0321-anchored-tags.md) on these conclusions. Its marked rows, pre-decoding bounds and semantic checks still have to hold. This only needs the integer marker count and membership. It never interprets a submitted ordinary c(x) as a natural number.

If either conclusion is false, the discrepancy has a nonzero residue for every such fixed c. The [two-pole bound](I0272-column-lookup.md) gives probability at most (N+|D|−1)²/q² over a field of size q. As with the product check, the probability is conditional on authenticating all remaining reductions against the same fixed values.

## Transcript and price

The early material consists of the signed tuple addresses and enough digits per ordinary count for the chosen honest maximum. Counts above that maximum need more digits or a correctly bound fallback. The verifier may reconstruct arbitrary field values for those digits. No per-count Booleanity or range argument is required here. The cost includes a fraction tree on the occurrences, evaluation on the dense table and the read of the committed counts. This can be more work per occurrence than a plain product.

The residual trace can finish at a read of the score, row reference, address-dependent start and tag. Fix any further weights from the application before verifying all address-dependent linear reads by a later indexed argument. In particular the residual poles cannot double as fresh tests on a histogram selected after those poles.

[Theorems F2299–F2302](../Akita/MarkerResidues.lean) and [axiom checks](../../bench/akita-opening-chain/results/marker-residues/axioms.log) cover the residue implication, fixed-table experiment and recovery for a typed residual predicate.
