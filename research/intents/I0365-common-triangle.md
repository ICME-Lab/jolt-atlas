---
id: I0365
from: [I0001, I0149, I0150, I0154, I0254, I0266, I0284, I0338, I0360, I0363, I0364, F0731, F0732, F0738, F1484, F1942, F2493, F2513, F2514, F2517, E02187, E02667, E02668, E02669, E02670]
keywords: [causal attention, common time, Akita, rank one rectangle, weighted sumcheck, partial sum, multilinear extension, zero mask]
---

# Can both ordered operands use the same physical time point?

In the [coefficient construction](I0363-causal-bands.md) the two time folds use opposite powers. Equal scalar folds alone would give equal coefficients on the two opposite off-diagonal inputs. A causal triangle needs one of those coefficients to vanish. Change the information available to the decoder in [I0364](I0364-band-rank.md) by exposing one weighted total before the polynomial.

Consider a single channel after contraction. On each side take public bitwise product weights, possibly different. Let a₀,a₁ and b₀,b₁ be their factors at the leading bit. X₀,X₁ and Y₀,Y₁ are the actual unweighted time halves. Let L and R be the two weighted suffix sums and write xᵢ=L(Xᵢ), yᵢ=R(Yᵢ). Let M be the same weighted causal form on the suffix, strict or inclusive. Maintain three scalar multipliers c,u,v for the triangle, the left total and the right total. The initial choice (1,0,0) checks the triangle alone. The old value is

    c [ a₀b₀ M(X₀,Y₀) + a₁b₁ M(X₁,Y₁) + a₁b₀ x₁ y₀ ]
    + u (a₀ x₀ + a₁ x₁) + v (b₀ y₀ + b₁ y₁).

## One common bit

1. Bind a claimed h for x₁. Then draw a fresh ρ.
2. Use public nonzero decoder weights p,q. Interpolate the following triples linearly from 0 and 1 to obtain c(t),u(t),v(t).

       at 0     (ca₀b₀/p, ua₀/p, (v+ca₁h)b₀/p)
       at 1     (ca₁b₁/q,    ρ/q,         vb₁/q)

3. Bind the polynomial H subject to the claimed old value equaling pH(0)+qH(1)+(ua₁−ρ)h. Draw a fresh t afterwards. For the honest polynomial and common folds X(t)=(1−t)X₀+tX₁ and Y(t)=(1−t)Y₀+tY₁ the next statement is

       H(t) = c(t) M(X(t),Y(t)) + u(t) L(X(t)) + v(t) R(Y(t)).

4. Repeat with this updated triple. At a singleton M is the product for inclusive order and zero for strict order. Both totals are the original multilinear reads at exactly the same time. They still require authentication, including any earlier channel contraction. [F2493](../Akita/CommonSquares.lean) gives the common-coordinate extension rule.

For the true suffix functions the decoded old value minus the true old value is exactly

    (h−x₁)(ua₁−ρ+ca₁b₀ y₀).

For a fixed false target and fixed h, at most one ρ can make the honest polynomial decode to the claim. For all other ρ the bound polynomial differs from the true one. If both have degree at most D then at most D subsequent time challenges can make the new claim true. In a field of size Q this gives (1+D)/Q per round with the indicated order of independent uniform challenges.

## Price and use

Set (p,q)=(a₀b₀,a₁b₁) if both are nonzero. Then c(t)=c and D=2. Otherwise p=q=1 always works with D≤3. No assumption on p+q is necessary. One can transmit H(0) and the coefficients of t(t−1) times a polynomial of degree at most D−2 in the interpolation formula. Infer H(1) from the target using q. Together with h this costs three field elements per ordinary bit and at most four in the fallback. The two challenges have different roles.

A suffix prefix scan provides each required pairing. Evaluate a quadratic pairing from its two diagonal values and its curvature on the input differences. If a diagonal coefficient is known through the old target, one of the scans can sometimes be avoided. All scans together are linear in length. This reduction stores no vector of historical h claims at the verifier. It reveals h and assumes no privacy property.

The method fits the [common-time trace](I0254-packed-trace.md) only if all the relevant challenges and channel projections can be scheduled in that order. A simultaneous sum may require a separate total for each independent rectangle. A sum of terms with incompatible diagonal weights can use the cubic choice. The [physical key transpose](I0284-physical-keys.md) remains a strong control. In particular, a second time reduction in that approach may be shared with other claims. No overall speed comparison follows from the bit count.

See [F2520–F2525](../Akita/CommonTriangle.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/common-triangle/axioms.log).
