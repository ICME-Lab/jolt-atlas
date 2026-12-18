---
id: I0691
from: [I0001, I0268, I0446, I0521, I0522, I0525, I0529, I0601, I0608, I0657, I0659, I0684, I0686, I0687, I0689, I0690, F0058, F1749, F3039, F3197, F3410, F3506, F3562, F3563, F4109, F4421, F4503, F4504, F4510, F4768, F4791, F4812, F4829, E04673, E04832, E04875, E04877, E04878, E04879, E04880, E04883]
keywords: [normalization certificate, coarse moment, signed lift, residual digit, implicit prefix, exact rounding cell, Akita, one scalar]
---

# Can one short mixed sum certify the canonical direction?

For a positive integer target energy A and a row X, use [the ratio rule](I0684-ratio-direction.md) at unit steps. The scale is N/D with N=2⟨X,h⟩ and D=A+S, S=‖h‖². A candidate needs exact nearest rounding at this scale, even when neither N nor D is opened.

Take a public integer center c and a stride B. Let the signed direction h and upper digit u be bound before the check, with a virtual low l fixed by X=c h+B u+l. Use bounds H,U,V on the three magnitudes. For a fixed integer K≥U form

    t = K(S−A)+⟨u,h⟩ = Σ hᵢ(Khᵢ+uᵢ)−KA.

Can a single zero test or a short range |t|≤T<K suffice? Identify conditions checked solely on public parameters and the range domains. The scale of this moment depends on K rather than the much larger c. Price the separate lift of X from its authenticated source.

## Sufficient conditions

Let L=Σ|hᵢ|. By [F4830–F4834](../Akita/CoarseMoment.lean), |t|≤T implies K|S−A|≤T+UL. For K>0, U≤K and T<K, integrality gives |S−A|≤L. Choose a positive integer b and a public W with

    A+n b(b+1) < 2b(W+1).

The integer inequality (|h|−b)(|h|−b−1)≥0 gives L≤W. In particular D≥2A−W. The identity

    N−cD = 2Bt + (c−2BK)(S−A) + 2⟨l,h⟩

makes the uncertainty of the ratio much smaller than the scale. For B>0 and nonnegative g require

    2BT+(|c−2BK|+2V)W ≤ g(2A−W),
    2(BU+V)+g(2H+1) < c.

The first condition gives |N−cD|≤gD. The second implies N>0 and |2(DXᵢ−Nhᵢ)|<N throughout the row. [F4835–F4839](../Akita/CoarseCells.lean) recover the [unit grid](I0686-ratio-grid.md) at the exact ratio. Only the intervals are conservative. The accepted integer output is canonical.

## Two lifts in order

Suppose |Xᵢ|≤J independently of this check. Authenticate h,u,l,t in their integer alphabets. For modulus m check the input representation and the moment as congruences. It suffices to have

    J+cH+BU+V < m,
    K(nH²+A)+U n H+T < m.

[The distance argument](I0659-centered-lift.md) first recovers both integer relations from the raw bounds. Only then use the much tighter energy estimate. [F4840–F4843](../Akita/CoarseLift.lean) perform this composition. When X is an implicit prefix the source must supply its independent lift or a compatible integer bound for the entire linear form.

For example take n=1024, A=2²⁶, b=256, W=262656, H=8192, K=32767, U=32630, V=65535 and T=4096. For 20000≤B≤40000 and |c−2BK|≤K use g=324. At the weakest margin the strict inequality reads 1310639810<1310647233. For J=2⁶² and m=2⁶⁴−59 both lifts hold, even if U is raised to K for the lifts alone. These parameters demonstrate feasibility. They give no rate of interior rows.

## Cost and limits

Compared with [the earlier fold](I0657-swap-fold.md), the quadratic read uses h and Kh+u. It has no X factor. When t is zero the reader checks one equation per row. Otherwise charge one signed interval per row and its connection to the sum. A virtual l still needs a range and a linear link to the source. Charge the chosen center, stride or their derivation, early words, valid ranges, routing and every exceptional position. These implications assume authenticated equalities and ranges and give no bound on cryptographic error.

[Balanced rounding](I0690-bounded-digits.md) suggests the converse. It requires a separate proof of the low alphabet and an exact route for boundary cases. An honest row can have every coordinate at a half tie.
