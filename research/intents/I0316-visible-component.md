---
id: I0316
from: [I0051, I0296, I0312, I0314, I0315, F0049, F2192, F2193, F2230, F2243, F2244, E02509]
keywords: [negacyclic modulus, splitting field, visible error, signed shift, distance, polynomial representative, model registration]
---

# Which field sees a wrong negacyclic answer?

[The lattice-walk test](I0315-lattice-returns.md) requires a finite field with a surviving discrepancy. Use any finite coefficient field F of characteristic p=2⁶⁴−59. Fix the intended and supplied answers in normal form, with polynomial degrees below S=2^(k+2). Fix every other input to their decoder as well. If the decoded claims differ, some representative wᵢ of their difference is nonzero.

## A field for the analysis

In the splitting field of P=X^S+1 over F there are S distinct roots since p does not divide S. The nonzero wᵢ has fewer roots than that. Choose a root z of P with wᵢ(z)≠0. This uses no randomness from the subsequent walk. It works even when a discrepancy vanishes in many other components. The extension is finite. The verifier need not compute it or find z.

For a fixed integer matrix E let d be a lower bound on the support size of Eu over all nonzero u over every field of characteristic p. For a given residual, a bound valid in this particular splitting field suffices. The uniform premise is convenient for a reusable distance proof. Fixed integer entries commute with evaluation, so at least d positions of the encoded discrepancy survive at z.

If the full projection equals zero modulo P, then

    Σⱼ (E w(z))ⱼ εⱼ z^aⱼ = 0

for the same sampled signs and shifts. This uses the coefficient-field inclusion on the original prime-field labels. Apply [F2243](../Akita/LatticeReturns.lean) to this one scalar equality. Pay no factor for the number of roots. Requiring P to divide the polynomial response is essential. The test would not follow from an arbitrary publicly selected scalar coefficient of that response.

## Scope

[Theorems F2245–F2252](../Akita/VisibleComponent.lean) and [axiom checks](../../bench/akita-opening-chain/results/visible-component/axioms.log) remove the field-selection premise for a fixed wrong claim. The decoder may use any specified operation, including an exact short integer decoder. Polynomial representatives must have the stated degrees, since distinct representations of the same residue could have different external meanings.

A full protocol must still force the response equation and keep the original inputs fixed before sampling. Honest shortness, the code distance, the numerical walk bound, model registration, verification of any further scalar reductions and reuse of randomness are independent concerns.
