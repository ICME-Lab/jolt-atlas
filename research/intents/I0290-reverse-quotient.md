---
id: I0290
from: [I0001, I0144, I0172, I0220, I0265, I0266, I0285, I0286, I0287, I0288, F0058, F1972, F1974, F1976, F1986, F1988, F1989, F1990, F1992, F1994, F1995, F1996, O0116, E02362, E02363, E02364, E02365]
keywords: [reversed quotient, extremal mark, quantized attention, short signed digit, deferred lookup, integer diameter, Akita]
---

# Can a short quotient replace the committed remainder?

A large radix makes a remainder expensive to store. A coarse quantized output can depend only on the much shorter quotient. In [the earlier extremal encoding](I0287-extremal-mark.md) the residual and quotient keys use the same orientation. Changing one sign permits a tighter interval and a different use of the final fraction round.

## Two copies of one exceptional symbol

Take an integer radix B>1 and interval size Bt of the output function with t a positive integer. Fix an arbitrary field maximum per row, the true scores and one signed word per live pair. Recover q by an affine translation of that word. With D the maximum minus the score use

    a = D−Bq,     b = B−1−q,      a,b ∈ [0,B].

On an ordinary pair take q=⌊D/B⌋, on one chosen maximum take q=−1. Both keys then equal B on the mark. Ordinary ties at D=0 remain valid. Use the function e at address ⌊(B−1−b)/t⌋ on ordinary b, and at address zero on B. It is harmless for e to take those values on a as well in [the projected table](I0286-affine-lookup.md). Charge its extra cross total.

Test the mark at b=B with coefficient χᵢ+B−a and require exactly 2H occurrences of B across both keys of H live rows. The [nonnegative projection](I0287-extremal-mark.md) forces one b mark per row with a=B there, subject to its row challenge, membership and characteristic bounds. These H pairs already account for all 2H hits. Without the total, a=B and b=B−1 could label D=B as zero for t=1. This counterexample concerns the address even if a particular table has equal adjacent outputs.

On each mark D vanishes in the field, so the candidate is an actual score. For ordinary pairs lift the affine equation once |D| and B² are below half the characteristic, including the full range of malicious keys. The recovered gap is nonnegative, strictly below B², and the address is ⌊D/(Bt)⌋. No range of a submitted word is assumed in this implication. Full B² coverage with a second code for zero needs at least B+1 symbols by F1988. Distinct integer representatives therefore require diameter at least B. This encoding meets both bounds.

## Matching a source to the digits

Use q+1−2^(w−1) in the [signed source class](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/committed_source.rs#L272-L274). Within the radix square a w-bit honest encoding exists exactly when D<B(2^w−1). The signed bound controls the representation of a correct computation. It never justifies accepting a false address.

| Q10 choice | Radix | Honest gap coverage within the square | Shared alphabet size |
|---|---:|---:|---:|
| 16 bits | 65536 | [0,65535·65536) | 65537 |
| 10 bits | 1048576 | [0,1023·1048576) | 1048577 |
| 13 bits | 1048576 | [0,8191·1048576) | 1048577 |

The [nine observed maxima](../../bench/akita-opening-chain/results/attention/quotient.csv) fit in the ten-bit choice. The 13-bit choice includes the full unsigned 32-bit interval. Larger gaps allowed by the absolute score envelope still need another representation. Shrinking the quotient grows the public table. A smaller honest b interval can also restrict the support of the full field histogram if its membership is checked separately. Compare that option to a public correction list and to exploiting a constant tail of e.

## Choose the affine correction by the cheaper read

For a public weight r on a and any earlier weight μ on b, mix the denominator with l times the numerator at pole z. Write A=z−a and C=z−b. Use

    AC + l(rC+μA) = A(C+lμ) + lrC.

The [first sibling reduction](I0288-asymmetric-leaf.md) keeps only lrC as its pending term. Let x denote the new endpoint weights of mass one and y the weights for the pending term. Bind U=Σ xᵢaᵢ and independently check that read. The rest is

    (z−U)z + lzΣ yᵢrᵢ − Σ [(z−U)xᵢ+lyᵢrᵢ] bᵢ + (z−U)l Σ xᵢμᵢ.

Only the quotient has two masks. In the [row expression](I0285-attention-rows.md) the value-dependent component and the score in the mark weight use the new mask alone. All terms in μ still need their actual Boolean-index transpose. This identity has no implication for the price of interior fraction merges.

[F2012–F2022](../Akita/ReverseQuotient.lean) and [axiom checks](../../bench/akita-opening-chain/results/reverse-quotient/axioms.log) cover the arithmetic implications and terminal. The table proof, the score and value reductions, the honest input envelope and Akita security have separate obligations.
