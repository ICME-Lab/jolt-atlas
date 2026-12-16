---
id: I0473
from: [I0048, I0049, I0205, I0468, I0471, I0472, F0049, F3230, F3233, F3242, F3244, E03361, E03362, E03363, E03364]
keywords: [Akita, checkpoint, extraction, witness map, weak opening, integer quotient, signed normalization, application relation, field counterexample]
---

# Can a short product be used without testing every application candidate for it?

[Integer recovery](I0472-packed-division.md) relies on the short product of a particular packed source. The application uses the source alone as its candidate. The efficiently checked equalities involving that candidate need not imply the stronger integer semantics for every field vector.

## Change the witness conclusion

The distinction matters in [Akita, Definition 10.16 and Theorem 10.45](https://opencryptology.org/2026/1983/text). The application condition (c) of Theorem 10.45 uses a terminal row on arbitrary projections. The row by itself need not imply a weak opening. Start with an independent checkpoint argument for a field relation. It must handle the ordinary segment and terminal tests for its whole candidate space.

Suppose the suffix certificates include the root weak opening of Proposition 10.44. In tracing a successful certificate back through the application, plain stages keep that certificate and checkpoint stages restrict it to a subset. This is also required for the [later histogram checkpoint](I0205-bin-checkpoint.md). Keep the same candidate projections, bad bits, witness function and tests. F3248–F3249 give the logical step at Definition 10.16(viii). For each surviving certificate apply the arithmetic implication to its witness, with the short product from its own suffix. The original maps are still efficient. The implication does not call for deciding whether an arbitrary candidate admits such a product, or for equal multipliers on different forks. The applicable loss terms of the field proof are unchanged.

## Example with q=65437

For a [normalization word](I0471-small-norm.md), take integer N,H,R subject to |N|<420000000000, |H|≤127 and 0≤R<q. At every site require the field equation

    N + 32718 − R = q(v + 65536H).

The constant v=1/q, N=−32717, H=R=0 passes. The required quotient is zero. F3247 excludes a short product for this v under the stated bounds. This is a counterexample for the unqualified field implication only.

F3245–F3246 show that if the very same v is packed in complete coefficient words with the weak product, v+65536H equals the field image of the prescribed integer at every position. A separate range on v is unnecessary for this conclusion. This alone does not make v the unique canonical signed low part or authenticate H as a canonical directory. Require all downstream uses to depend on the recombined value or prove the extra representation predicates. Each word needs a valid bound, including inactive slots. Registering unrelated sources in the same word can invalidate the argument.

See the [formal statements](../Akita/WeakCheckpoint.lean) and [axiom check](../../bench/akita-opening-chain/results/weak-checkpoint/axioms.log). These establish the arithmetic and the subset argument. The formalization takes the field checkpoint result and the weak source as premises. It does not construct a full application proof, prove the PCS theorem, or justify a noninteractive transform.
