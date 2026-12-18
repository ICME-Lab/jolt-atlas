---
id: I0749
from: [I0289, I0465, I0734, I0744, F0931, F2005, F2007, F2011, F5510, F5553, O0401, O0402, E05325]
keywords: [rank one, quadratic projection, mixed terminal, affine value, reflected pair, fraction, equality sumcheck]
---

# Does the last transition need the four raw coordinates?

I0289 rejected a projected product for an interior layer. In the 4B path the final read goes to another linear reduction. It has no next nonlinear gate. This removes the charge for recovering four raw coordinates. The earlier cost comparison now has a different answer under its own arithmetic model. Test on the last layer before considering a longer projection.

## Commit to a correction first

Write the two sibling parent claims at the inherited suffix as (Nᵢ,Dᵢ). The indexed children at a Boolean suffix have coordinates (u,A) and (v,B), where A=z−g₀ and B=z−g₁. Send Tᵢ, the same suffix projection of u·v, for each sibling before drawing t. Project the parent into

    Dᵢ + t Nᵢ + t² Tᵢ = Σ eq · (A+t u)(B+t v).

Pay two field units for a false fixed primary pair even when T is adversarial. Use the retained sibling sumcheck with scalar gates. At the end send only the two projected scalar children, draw the fresh low coordinate r and use exactly one linear claim on the true table functions. For a fresh multiplier g the right-hand side is g·(z−interpolated scalar). The coefficients of the key and weight reads are g and −g t. Include the dictionary tail, padded (0,z) leaves and the vanishing last-column branch. Keep the coefficient −g t for the dictionary even when the live weight mask vanishes. Fix T before t, the outgoing scalars before r, and all five terminal claims before the final multipliers.

This exchanges two outgoing fields for two incoming fields. The projection loss increases by one field unit per transformed stage over the standard two-coordinate comparison. The endpoint comparison is over a single fixed scalar line even when t is zero. Recheck any other claim using the old independent coefficients before transferring this substitution. Local error counts do not imply a whole-system estimate.

## How to find T

The direct GPU control forms the two weighted sums of adjacent products. Another implementation can exploit F5510. For each head and row let w(t,k)=aₜ+bₜVₖ. For fixed parity of the adjacent pair index j and each direction maintain three weighted prefix sums of 1, V₂ⱼ+V₂ⱼ₊₁ and V₂ⱼV₂ⱼ₊₁. A whole run then uses only a², ab and b² as coefficients. Reflect both the key order and the suffix weights below the diagonal. For even upper query t one pair splits between the two rows. The two values are Vₜ and Vₙ₋₂₋ₜ. For odd t the two runs meet directly. Each key and each query participates in constant prefix work per head. The single diagonal slab and the other site kinds can use direct products.

Compare the direct cost of 19m−9 field products at 2m parents with 4m for the projection, 10m−6 for scalar rounds and a separate cost for T. With direct pair computation and weighting this gives 18m−6. Already stored products give 16m−6, with storage traffic charged separately. If T is available by shorter contractions the saving can be larger. This ledger does not include memory effects, leaf creation, tag draws or the rest of the proof.
