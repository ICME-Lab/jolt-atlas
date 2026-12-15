---
id: I0220
from: [I0001, I0156, I0167, I0172, I0187, I0209, I0216, I0218, F0753, F0945, F0955, F0959, F0960, F0961, F0963, F1468, F1474, O0071]
keywords: [weighted lookup, Cauchy matrix, multilinear extension, batch inversion, public denominators, two points, affine batch, Akita]
---

# Can the reader evaluate the two small denominator tables directly?

[O0071](../observations/O0071-two-point-request.md) has two depth-16 fraction trees in addition to the seven input groups. Revisit the decision in [I0172](I0172-late-residues.md) to minimize public reads. [LogUp-GKR](https://opencryptology.org/2023/1284) supplies the rational reduction. The table keys are public and few enough to also test direct coefficients in an ordinary [sumcheck](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf).

## Fixed order

Keep the original commitments, the raw input reduction and the late Akita group for the two fields C and m. Absorb the unshifted exponential claim E and the late commitment before sampling either pair of slope μⱼ and pole zⱼ. Demand nonzero denominators for every input group and every public key a. Fix all input roots before sampling new independent rⱼ. For each copy let Rⱼ be the sum of its seven ratios. Put Pⱼ(a) = 1/(zⱼ − a). Test

    E + Σⱼ rⱼ Rⱼ = Σₐ C(a) [e(a) + Σⱼ rⱼ Pⱼ(a)]
                      + Σₐ m(a) [Σⱼ rⱼ μⱼ Pⱼ(a)].

There are still two separate comparison obligations before the new draw. A false fixed vector can pass this extra projection at cost at most one field unit. Dishonest root reductions and false sumcheck continuations are separate obligations. No comparison is squared after the r draw.

## Terminal and comparison

At the terminal y compute Pⱼ(y) as the multilinear evaluation of the public reciprocal column. Taking a reciprocal after interpolation gives a different answer. Evaluate e on the high twelve coordinates, then authenticate the ten signed limb reads at the original single point. Check [prefix-product inversion](https://docs.rs/ark-ff/latest/ark_ff/fields/fn.batch_inversion.html) with explicit rejection of zero. A small tile can limit workspace. Measure verifier time as well as proof bytes, authenticated reads, peak memory and application calls. Compare against both independent table descents on the same full request.

## Algebra

[F1497–F1508](../Akita/DirectBins.lean) establish the nonzero-denominator requirement, scan inversion, column contraction, terminal, fresh affine test and two ordering counterexamples. They predict removal of 274 application draws and 8,832 application payload bytes at this shape. They leave the opening and nonlinear oracle work to measurement. [Axiom inspection](../../bench/akita-opening-chain/results/direct-bins/axioms.log) covered every statement.

[O0072](../observations/O0072-direct-bins.md) records the five completed public replays and packet differences.
