---
id: I0167
from: [I0001, I0128, I0145, I0147, I0148, I0150, I0154, I0156, I0157, I0164, I0165, I0166, F0667, F0718, F0734, F0836, F0867, O0021, O0028, O0030]
keywords: [binary multiplicity, histogram, lookup argument, FlashProve, weighted lookup, support bitmap, square and multiply, Akita]
---

# Can Akita authenticate all lookup multiplicities in the existing four groups?

[The selected-key proof](I0166-selected-keys.md) transmits a public 65,536-entry u32 histogram for residual ranges, one or four for attention ranges and another for the quotient lookup. Each histogram costs 262,144 bytes. The last also determines the indices of the weighted sums sent later in the proof. Removing all counts without replacing that index set would leave the verifier unable to parse the proof. These tables have fixed size, so measure both short and long requests and compare against lossless compression.

## Starting point

Use the binary multiplicity method of [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L125-L197), including [the total LP2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L898). Its [prior art](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/PUBLISHED-WORKS.md#L207-L212) includes Arya appendix B.5 for binary exponents and [Papini and Haböck](https://opencryptology.org/2023/1284) for the product identity. Keep the [large key side](I0156-paired-trees.md) unchanged. The weighted lookup retains the numerator check of [I0150](I0150-shared-attention.md). A [logarithmic derivative on every scalar key](I0145-head-check.md) would change this control.

## Use the existing shifted word evaluator

Fix 32 bit planes bᵢⱼ in the state commitment before any lookup challenge. The unmasked verifier can receive 32 roots together, test their weighted product by 31 squarings and 31 multiplies and join them at a fresh five-coordinate point. For the scalar blocks let cᵢ = Σⱼ 2ʲ bᵢⱼ. Prove that each bit is Boolean and that Σᵢ cᵢ = n for the exact number of included leaves, including existing padding. Define D = 65,536·(2³²−1). For the same nonzero z as on the key side form

    Gⱼ(z) = ∏ᵢ (z − i bᵢⱼ)
    ∏ⱼ Gⱼ(z)^(2ʲ) = z^(D−n) ∏ᵢ (z − i)^cᵢ.

The zero bits contribute a known power of z. The term for i=0 is independent of its digit, so the total must be checked even when no nonzero digit is changed. This convention allows the existing [16-bit leaf reduction](I0164-product-leaves.md). Reject z=0. After the count and bit constraints the nonzero dummy power cancels pointwise. Use the original degree for each block and include the risk of a zero challenge separately. Never compare the degree D against the field size as if the dummy power survived. Keep the original distinct challenges for large blocks.

## Exact support for the quotient lookup

Write Sᵢ as a public bit. Absorb the 8,192-byte bitmap along with the commitments and send one weighted sum for each set bit in increasing order before drawing the fraction point. The private planes represent cᵢ = mᵢ−Sᵢ. Prove

    Σᵢ cᵢ = n − |S|,       Σ_{i outside S} cᵢ = 0.

All sums of the 32-bit residual counts are nonnegative integers below 2⁴⁸. Their field equalities are integer equalities here. Multiply the table-side product by ∏_{i in S} (z−i), recover the full m product and compare it to the fraction tree denominator. Check the numerator as before. This prevents a zero weighted bin from concealing an invalid key, and prevents spurious zero-support rows. The bitmap and weighted sums are still public. No masking is claimed.

## Join to the same state point

At a table terminal use the read Σᵢⱼ eq(y,i) eq(v,j) i bᵢⱼ = z−leaf. This uses the multilinear extension of the pointwise product i·bᵢⱼ. Multiplying two evaluations at a non-Boolean point would generally fail. Add the read, total, off-support sum and a random equality-weighted bit check to the state sumcheck with fresh coefficients. Fold the pointwise public coefficient along with the bit. The maximum individual degree stays three. At the terminal the public row factor Σᵢ i eq(y,i) eq(x,i) can be evaluated by updating its mass and first moment one bit at a time. The bitmap needs just one projection. Include the large first pass, changes in Akita plans, the sumcheck and all opening sizes in the comparison.

## Formal scope

[The table identities](../Akita/Multiplicities.lean) include the zero exponent correction, detection of an out-of-table key, field cancellation and two counterexamples. [The projected reader](../Akita/CountRows.lean) uses F0722 to interpolate the weighted bitness term. A Boolean pair contributes either zero or its weight to first curvature. Later folded pairs are field elements and require their weighted squared difference. The switch to the bit axis recovers the original individual polynomials. See the [table](../../bench/akita-opening-chain/results/multiplicities/axioms.log) and [reader](../../bench/akita-opening-chain/results/multiplicities/projected-axioms.log) axiom checks. These identities alone cannot certify the adaptive protocol or its implementation.

## Result

[O0032](../observations/O0032-multiplicities.md) compares eight original packets and the lossless transport. The support bitmap and the numerator messages remain public. A separate question concerns [the signed high parts](I0168-channel-slots.md).
