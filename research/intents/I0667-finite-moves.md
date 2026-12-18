---
id: I0667
from: [I0001, I0071, I0118, I0198, I0435, I0440, I0477, I0658, I0665, I0666, F0419, F0420, F1275, F2996, F3264, F4551, F4557, F4561, O0358, O0359, E04730, E04731, E04732]
keywords: [finite differences, functional degree, connected component, forward test, fixed mass, integer simplex, modular identity, composite modulus]
---

# How few input patterns can certify a shared residue for a whole family?

The [matrix example](../observations/O0359-axis-grid.md) has an exact mass and many possible input rows. Can tests on a few rows certify a congruence for every row? Seek a result that also applies to [normalization energies](I0477-norm-lattice.md). [Small-grid finite differences](I0118-small-grid.md) previously served a different role. The scan found no external theorem path for F0419, F0420, F1275, F2996 or F3264.

[Schauz, §3](https://arxiv.org/pdf/2103.16467#page=7) relates functional degree on integer grids to binomial interpolation. Here we only need a zero test and want it to hold for general state changes, including maps with no inverse. Fix moves Tᵢ on states X and responses in an additive group. Define a first difference by Δᵢf(x)=f(Tᵢx)−f(x). Suppose every difference of order d+1 is identically zero. If the response vanishes on states reached from one point by at most d forward steps, does it vanish throughout the component, including along edges traversed backwards?

Consider moving units of integer mass away from one input coordinate. For M≥d all test patterns are legal nonnegative rows even though the difference identities can be proved on arbitrary signed inputs. For a modular response avoid dividing by any factorial. In particular even moduli matter for low digits. Separate the complexity of a registration test from the cost of using its result in a proof.

## Result

[F4562–F4566](../Akita/FiniteMoves.lean) prove the component test. For the induction, each first difference passes the tests one degree lower. This establishes equality along each edge throughout the component. The zero at the origin then propagates in either direction. Commutativity or invertibility of the moves is unnecessary. An additive homomorphism preserves the degree bound, which gives an integer divisibility test for arbitrary moduli.

The component theorem assumes a global bound on the mixed differences. Testing a few inputs of an arbitrary lookup table cannot establish that bound. For translations on an additive group, F4565 covers every signed integer combination of the elementary increments. F4566 spells out the degree-two test, including repeated moves.
