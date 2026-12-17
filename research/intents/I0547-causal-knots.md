---
id: I0547
from: [I0001, I0155, I0260, I0272, I0432, I0443, I0445, I0453, I0454, I0459, I0488, I0490, I0529, I0532, I0542, I0544, I0546, F1801, F1802, F3022, F3090, F3091, F3321, O0170, O0172, O0175, O0179, O0181, O0201, O0202, O0229, E00359, E00916, E03826, E03827, E03834, E03835, E03836]
keywords: [causal suffix, public position, repeated token, shared knot, SiLU, tangent, weighted lookup, virtual channel, low-degree projection]
---

# Can public token repeats replace most FFN table occurrences by low-degree products?

The [constant gate](I0453-affine-channels.md) lost quality on new contexts. A [calibrated cubic](I0488-cubic-read.md) performed better locally, with a large integer cost. Test one expansion point for each public group within the supplied prompt and response.

## A causal knot

At position t, group by the visible suffix of length n including the token at t. Distinguish short initial prefixes by length. Map t to the first position a(t) with that exact suffix in this request. In a routed model include the expert and authenticate any private choice. For one channel let G,U be the exact Gate and Up projections and g=G at the anchor. Approximate the activation by

    V(g) + (G−g) S(g).

On the anchor the correction vanishes identically. On a repeated suffix the new function is determined by already available information. Every original input, causal computation, prediction and stop remains present. A policy using a later position to choose the anchor or slope would change this property. Compare several public suffix lengths and full channels on frozen states. Measure preservation of quality before comparing proof times.

## One key per group and channel

With time projection α, projected Down weight b and groups C, form

    M_C = b Σ_{t∈C} αₜ Uₜ,
    N_C = b Σ_{t∈C} αₜ Uₜ (Gₜ−Gₐ₍ₜ₎).

Use the coefficient of z² in (1+zM_C+z²N_C)(S+zV). It is M_C V+N_C S. This is the [guarded column test](I0272-column-lookup.md) with one key at the representative. Bind the definitions before the draw. There is no need to prove a lookup at every later Gate address. Still charge an occurrence for every channel retained individually, embedding verification, any integer bounds, multiplicities, all reduction messages and their Akita terminals.

With terminal direction η on groups, the linear term uses time weights αₜη_{a(t)}. Its Up projection is linear on one contracted input. The correction on duplicates uses the product of Up and a projection of the difference between the current input and the anchor input. Prove this product with the public weights on the duplicate subset. One can contract both inputs back to the original positions at the terminal. Account for both directions, any change of number of padded blocks and separate per-layer masks. Aggregate on Boolean positions before taking multilinear extensions.

## Integer alternatives

Choosing the coarse linear Gate of [I0546](I0546-direction-grid.md) as an alternative knot retains every occurrence and may reduce the alphabet. If G−g also has a digit polynomial Δ(z), use [the two-variable column](../events.md) from E03827 to include the slope in a total precision budget. Full evaluation requires the value and slope columns on identical support and an integer lift for every trajectory. The initial real comparisons isolate approximation error without establishing these conditions.

[F3680–F3686](../Akita/CausalKnots.lean) and the [axiom audit](../../bench/akita-opening-chain/results/causal-knots/axioms.log) establish the grouping, correction, coefficient and diagnostic identities. A scalar hindsight fit minimizes its channel residual before Down. It need not minimize a projected update.

The [fixed suffix comparison](../observations/O0253-causal-knots.md) leaves considerable displacement even after channel selection. A causal predictor that approaches the hindsight scores might reopen grouping. Favor other ways to lower the cost of each nonlinear occurrence until then.
