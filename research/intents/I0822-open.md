---
id: I0822
from: [I0798, I0799, I0807, I0808, I0810, I0819, I0820, I0821, F6222, F6231, F6363, F6587, F6617, F6690, F6844, F6877, F6918, F6953, E05823, E05824]
keywords: [native row, public opening, delayed digit tests, signed array, three grids, chronological verifier]
---

# Which statements can one native scalar opening recover?

Take arbitrary decoded histogram, trace and model grids. The later checkpoint needs the complete low vectors of the first and last, and a zero signed functional on the trace. The recoded equations also need the two digit lines and 33 reconstruction rows of [I0820](I0820-guards.md). All are needed on the same candidate, including when its virtual words have no established interpretation yet.

## Public order

Fix both low points and all their posted values, then the entry for the signed functional. In the recoded mode first make the additional draw below. Execute the 30-variable signed sumcheck against the resulting entry. Post the trace evaluation, draw the two high points together, combine the low reports at these points, then draw the batching scalar $z$. Submit one Akita row with the three concatenated points and the weighted reports in order $1,z,z^2$. [F6954–F6956](../Akita/Q4OpenView.lean) give the exact identity with the quadratic in the three evaluation errors. They work on the complete $2^{26},2^{30},2^{32}$ grids. No interpretation of the cell values enters this identity.

On a clean path the quadratic test forces all three errors to vanish. Equality at the sampled high points then gives equality at every low block. The trace evaluation completes the last product and recovers zero of the signed functional. See [F6957–F6959](../Akita/Q4OpenFlow.lean) and [F6960–F6961](../Akita/Q4OpenRead.lean). The charge in field units is $60+8+2=70$.

## A public probe for the recoded equations

Use a blank word function, the posted count header and the physical bit cells. For every proposed raw trace form the two digit errors and the 33 reconstruction errors. At a fresh common 14-variable point, combine these 35 projected rows with fresh coefficients. With the base entry fixed, add the single entry obtained from the zero and basis samples of this affine increment. The verifier can compute the coefficients with no trace. [F6962–F6965](../Akita/Q4PublicProbe.lean) prove the identity on every raw table where the header and bit assignment agree. Arbitrary virtual word values give the same increment.

[F6966–F6968](../Akita/Q4OpenTail.lean) recover zero of the base entry and all the delayed rows. The extra price is 15, giving 85 total. At this point the count program at the earlier checkpoint can establish good counts and stability before using any return condition involving virtual words. This maintains the activation order from [I0821](I0821-front.md).

## Interface to extraction

[F6969–F6972](../Akita/Q4RootFlow.lean) read the unique accepted output from the public log, generate the book and derive the result from cleanliness and the one native equation. Reading and gate validation ignore the analytical tests on a candidate. The entry supplied to the computation must be fixed by the preceding public transcript, and [I0810](I0810-affine.md) supplies the relevant signed identities. Linking that computation to both checkpoint predicates and deriving the scalar equation from the original suffix remain separate steps. No conclusion about the security of the native primitive is used to prove this local implication.
