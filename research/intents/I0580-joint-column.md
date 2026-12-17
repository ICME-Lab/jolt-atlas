---
id: I0580
from: [I0001, I0272, I0327, I0433, I0435, I0436, I0443, I0456, I0480, I0502, I0529, I0532, I0533, I0536, I0539, I0559, I0561, I0565, I0568, I0575, F1807, F1811, F2309, F2310, F2957, F2969, F2970, F3022, F3282, F3563, F3578, F3579, F3581, F3582, F3603, F3604, F3797, F3799, F3800, F3853, O0248, O0261, O0276, O0279, E04052, E04074, E04075, E04077, E04078]
keywords: [Akita, virtual FFN, guarded lookup, displacement, common mass, predecessor, extension tag, omitted coefficient, joint histogram, Qwen3-0.6B]
---

# Can the attention and FFN residuals share one late column?

Start from the [chronological projection](I0529-prefix-terminal.md) or its [last-state restriction](I0575-deferred-updates.md). Every term must refer to the same model and fixed early inputs. Project and bind the individual test targets before using fresh multipliers to mix independently required equalities. This includes the mass slacks, every chronological coefficient, the unscaled last state when requested, and any sparse vocabulary terms. If a function is left implicit, fix its defining inputs before the test. Do not draw a multiplier and then accept an arbitrary split of one target.

## Preserve the integer computation

Use the actual [one-refinement labels](I0533-level-ffn.md). Each live hidden occurrence has a raw Q18 Gate key. Its two Up projections and two projected Down digits give linear polynomials U(z), B(z) in increasing refinement order. The projection on time and the coefficient of the update are included in a. For Gate use

    W(z) = 1 + z a U(z) B(z)
    L(z) = f₅ + z f₈.

The coefficient at z² of W L equals a times the two base products with f₈ and both single refinements with f₅. There is no double refinement. The guard uses the constant term of W. The shift by z used to align labels with a generic vector of columns in I0533 can be dropped when addressing the coefficient directly. Register the actual gate labels including the tails of the function. A finite domain can use checked distinct exceptions fixed before the column challenge. Include disclosure and rejection of addresses outside the domain.

For an ordinary gap use the current mass e, predecessor f, signed slack weights u,v and the projected difference w between the key value and its diagonal. Include time and suffix weights in w. The weight of a diagonal displacement is computed with the same mask. Use

    W(z) = 1 + z(w+u) + z²v
    L(z) = f + z e.

The coefficient is (w+u)e+vf. Include the exact total mass times the diagonal value separately. Here w includes a projection through O, which is still a function of the model. A [causal rectangle](I0433-sink-slots.md) supplies a possible occurrence layout. Do not interpolate a product as the product of two independently interpolated time vectors.

## A wrapped address needs only membership

In [the previous exact displacement](I0561-mass-isolation.md) the ordinary labels at the reduced address had to agree with the true ones. Instead choose a window width N between 32768 and 131072. Bind a nonnegative integer quotient j with jN≤5583880, zero by default. Read x=c−s−jN in the ordinary alphabet [0,N). For j>0 both true labels vanish. Use W(z)=1 there. The label L(z) at x is still the ordinary one even at x=0. It cannot contribute to degree two. The low coefficients of the message and the late vector must still include it. When wrapped and ordinary keys coincide, their weights add. Missing keys remain protected by the same constant guard.

This removes the separate zero-predecessor sum and any additional dictionary type at displaced positions. The list for honest inputs is exactly the positions with gap at least N. At N=131072 the largest quotient is 42. List offsets, quotient limits and the active mask must be fixed and checked. For a true score with absolute value at most 2775556, [the common lift](../Akita/MassIsolation.lean) remains sufficient even on a malicious quotient. Require the original two integer slack intervals after summing only unwrapped labels. With the registered zero tail and the same shift these give the true first crossing. Count the work of applying the mask to the V coefficients at the occurrence endpoints.

## One guarded table with two types

Use the quadratic extension as in [the singleton mark](I0480-guarded-pair.md). Encode a base key x of public base type t as ι(x)+ρ ι(t) for fixed ρ outside the base field. This remains injective even for malformed base-field values. Apply it at Boolean occurrences, before forming any off-grid projections. Require base-field provenance even on adversarial traces, including the shift, positions and all score factors. A free extension-valued key could cross types. Separate lookups are a fallback.

Let R be the true remaining scalar from the diagonal, embedding and sparse scores, with known constants removed. R may be an unevaluated expression in previously fixed sources. The mixed target is the coefficient of z² in

    M(z) = z² R + Σ W(z)L(z).

Bind the other four coefficients, then draw z. Register a single late Akita histogram C over the disjoint alphabet. At two independent poles after C require the original [weighted fractions](I0272-column-lookup.md). Require M(z)=z²R+Σ Cₓ Lₓ(z). In particular if R is deferred, both sides of this equation must reach the actual model and trace checks. The soundness comparison can subtract z²R symbolically without requesting a transmitted value for it.

For field cardinality q, n live occurrences below the characteristic and d alphabet elements, a false fixed coefficient or missing key then costs at most 4/q+((n+d−1)/q)² under the ideal hypotheses. A missing fiber alone has at most three exceptional column values. The poles, exact cancellation checks, late PCS, sumchecks and their error budgets, early trace binding, costs of forming the histogram, and Fiat–Shamir justification are separate obligations. Dummy leaves have zero multiplicity. Additional range families that produce the coefficients for this test have to reach their terminals before z. Endpoints produced only after z cannot be fed back into its target.

[F3878–F3883](../Akita/JointColumn.lean) and the [axiom audit](../../bench/akita-opening-chain/results/joint-column/axioms.log) cover disjoint types, honest quotient support, integer recovery, both coefficient identities and the conditional bound with the symbolic outside term. The physical index layout and terminal cost still need testing.
