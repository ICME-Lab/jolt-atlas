---
id: I0693
from: [I0347, I0446, I0521, I0529, I0538, I0657, I0659, I0684, I0686, I0691, I0692, F3039, F4503, F4504, F4510, F4758, F4791, F4833, F4838, F4842, F4848, F4851, F4852, E04684, E04687, E04832, E04845, E04885, E04886, E04887, E04889, E04890]
keywords: [exact scale, centered fraction, normalization, short moment, second projection, common factor, signed equality, field lift]
---

# Can one extra projection settle the exact ratio?

On a row outside the [interior](I0691-coarse-moment.md), admit the [full high alphabet](I0692-coarse-author.md) and a claimed positive ratio p/q=c+z/q. Require |2z|≤q. Do not assume it is the actual N/D. Ask whether the short lifted moment suffices to test the exact ratio with just one field equality. Avoid a required reading of S or a field lift of pD. Distinguish integer recovery of the fraction, exact local membership at the half-open endpoints, the cost of bringing X into a mixed projection and any claim of cryptographic soundness.

## Lifting the second equation

Use the input and moment checks in [F4842](../Akita/CoarseLift.lean) before testing any fraction. Then D=A+S≤M=2A+W and |N−cD|≤gD. Check qN=pD modulo m and require

    (qg+|p−cq|)M < m.

The difference q(N−cD)−(p−cq)D now lifts to zero, even if either product in the original comparison is too large. A uniform condition for 0<q≤M and |2(p−cq)|≤q is (2g+1)M²<2m. Any honest ratio with a full witness may use p=N and q=D. A reduced representation works too. There is no soundness requirement that q actually equal D. Sending the unreduced pair communicates D. Count that information separately from the equations.

[F4853–F4856](../Akita/CenteredRatio.lean) prove the transfer. At A=2²⁶, W=262656 and g=324 the worst product is 5868573959415529472. Reprice g if any range is widened. For larger targets or a failed public test a separate energy and centered residual lift remains an option.

## Which products are left?

For R=qN−pD and z=p−cq, the identity

    R = 2qBt + (q(c−2BK)−z)(S−A)+2q⟨l,h⟩−2zA

uses one more short cross alongside h² and hu. In a combination a t+b R take coefficients aK+b(2cq−p), a+2bqB and 2bq on h², hu and hl, with the separate constant −(aK+bp)A. The local low demand r l remains linear. [F4857–F4860](../Akita/RatioFold.lean) transfer the old [chronological reduction](I0529-prefix-terminal.md) and [implicit low terminal](I0657-swap-fold.md). The coefficient arrays refer to actual products at the original positions. Contracting them first and multiplying their evaluations generally gives a different polynomial.

Before the field weights, the coarse projection alone can use h against Kh+u in one matrix if this is the actual chosen second factor. The exact branch above can use three matrices of small inputs. A control with one lifted energy s=S−A and Z=c s+2⟨X−ch,h⟩ uses two matrices and a longer second input. The choice depends on the number of exceptional rows, required disclosures, coefficient binding and the cost of the different multiplication widths. No claim about timing follows from these counts.

The scale equation alone cannot establish the local cells. For |2z|≤q they are automatic in a narrower high range. The remaining signed tests must include negative half ties and exclude positive half ties. Price an exact route even if every position hits an endpoint.
