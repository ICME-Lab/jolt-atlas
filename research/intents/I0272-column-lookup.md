---
id: I0272
from: [I0001, I0145, I0154, I0172, I0180, I0193, I0216, I0220, I0266, I0270, I0271, O0072, O0113, O0114, F0949, F0953, F0954, F0956, F0958, F1047, F1053, F1797, F1801, E02212, E02213, E02214, E02215]
keywords: [weighted lookup, column reduction, Logup*, virtual output, sparse histogram, Cauchy matrix, committed inputs, Akita, repeated key]
---

# Can one late Akita vector replace many functions of a short word?

Suppose only projected claims about the graph of several integer functions survive. Each function can depend on one unknown short key. Its weight can depend on the address, prior draws and even other committed data. Ask for an indexed lookup with no separate commitment to these outputs, no 32-bit count vector and a single extension-valued vector indexed by the alphabet. The [Q10 weighted approach](I0172-late-residues.md), [slack nonvanishing test](I0180-slack-weights.md), [Logup* §4](https://opencryptology.org/2025/946.pdf#page=5) and [logUp-GKR](https://opencryptology.org/2023/1284) supply the ingredients. Study the number of columns, arbitrary signed weights, and forcing membership even at a position with zero weight.

## Fixed data and the column draw

Let D⊂F be a public alphabet. Bind all primary sources, records and offsets first. After reducing the application let N keys kᵢ and all Wᵢⱼ be fixed by those sources and the preceding draws. Let fⱼ be fixed tables, 1≤j≤d. The required relation includes every kᵢ∈D and

    v = Σᵢ Σⱼ Wᵢⱼ fⱼ(kᵢ).

On valid support v may include projections selected with new independent coefficients only after all their input claims were fixed. Charge that reduction separately. If the projected application is false, require an actual binding or algebraic check of the weights, including any dependence on untrusted data. No party may choose the functions, list or weights after the column draw. For reasoning about invalid keys extend every f by zero outside D.

Choose one of two reductions.

- Append a column with Wᵢ₀=1 and f₀=0. Pad to 2ᵐ columns with zeros for m=⌈log₂(d+1)⌉. Reduce the column bits by quadratic sumcheck, using a multilinear extension on each side. This costs 2m transmitted field elements. Every projection on the input side remains a linear combination of the original coefficient columns. The unseen weights and table values need not be disclosed at their original keys.
- For a single round take Wᵢ(X)=1+Σⱼ XʲWᵢⱼ, Tₐ(X)=Σⱼ X^(d−j) fⱼ(a). The coefficient of Xᵈ in P(X)=ΣᵢWᵢ(X)Tₖᵢ(X) is v. Bind every other coefficient through degree 2d−1. A fixed incorrect v can survive evaluation at a fresh r with probability at most (2d−1)/|F|, before considering later discrepancies.

Call the final polynomials Wᵢ(r),Tₐ(r) in either version. If a key a is missing from D, fix one such a before the column draws. The total weight of its fiber at the zero point is its integer multiplicity. This is nonzero if 0<N<char(F). Thus the probability that this particular missing key has zero aggregate weight at r is at most m/|F| or d/|F|. This argument does not union bound over every missing key. No assumption of distinct keys, random signs or equality-vector weights is required. Above the characteristic a different guard is necessary. Without the appended coordinate even two weights 1 and −1 on the same missing value can cancel deterministically.

## Between the column and the poles

Commit by Akita to the one late vector C indexed only by D, intended as Cₐ=Σᵢ:ₖᵢ₌ₐ Wᵢ(r). Demand both

    P(r) = Σₐ∈D Cₐ Tₐ(r)
    Σᵢ Wᵢ(r)/(z−kᵢ) = Σₐ∈D Cₐ/(z−a).

Use fresh independent poles after C is fixed. Reject a zero denominator on either side. A single pole has an error bound (N+|D|−1)/|F| for a nonzero discrepancy vector. Clear denominators over the union of distinct keys and D. A nonzero residue is visible at its own pole in the cleared polynomial. For a missing key the padded entry of any C is zero. For valid keys and a false continued target, passing the first identity requires a false C. Two independent comparisons with the same C square only this conditional pole error. Earlier errors at the column, later sumchecks, accidental hits of poles by an honest prover, PCS binding and Fiat–Shamir accounting remain separate. [The direct table reduction](I0220-direct-bins.md) can batch the three right sides only after their claims have been bound.

Represent each extension element of C by eight signed offset 16-bit words with canonical honest encodings. A Boolean alphabet of 65536 elements needs 524288 words before padding. Any fixed submitted words define their field value linearly. No count range is used. A fresh commitment boundary, reading the input weights at the fraction endpoint and an opening of the late vector are real costs. Do not assume that the original layout has spare positions or that a late array was known at the original commitment.

## Two applications

For [the Q10 word pair](I0271-qwen-translations.md) use the signed 16-bit alphabet for p and b. Include b as a second family of keys whose true function weights are all zero. The extra coordinate still enforces its range. On p use four functions c, f(x), h and the class with x=⌊p/16⌋. Take weights m+nd−l/16, nb, n and an independent class test. The d in this application is the activation shift divided by 16. Check the expected class against the precommitted record at every site by random projection. Add the direct p,b terms at the appropriate primary openings. There is no need to commit c, f, h or the rounded product separately.

For [the Maverick gate](I0270-sparse-branches.md) take A and up as keys on [−32768,32640). The two functions on A are the central membership bit and the ordinary SiLU extended by zero outside the central region. Require membership only when no exception is recorded. For down weights n, charge n·up·(1−e) to the SiLU and add n·up·Y directly. The up key has only the unit coordinate. The original scalar and class tests, the high word and the product are all required. This option removes another 16 full SiLU planes if all application reads can be routed as described.

For both examples the input numerators may depend on another committed word. Either reduce the weighted product itself or account for a separate application reduction. A fraction tree is costlier per node than a scalar product tree. Include the expense of the column coefficients and the late table before comparing the constructions.

[The formal single-draw result](../Akita/ColumnLookup.lean) proves the diagonal, degree, missing-key test and exact adaptive two-pole counting bound. For d≥1, N<char(F), M=|D| and q=|F| the false-acceptance bound for the stated identities is (2d−1)/q+(N+M−1)²/q². This is at most 8/q for 2×88,080,384 keys and four functions on a 65536-entry alphabet in the Q10 example. The [axiom check](../../bench/akita-opening-chain/results/column-lookup/axioms.log) includes that numerical comparison. These are ideal tests after the application projection. They do not cover the remaining sumchecks or the computational security of Akita.
