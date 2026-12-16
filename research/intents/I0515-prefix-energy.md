---
id: I0515
from: [I0001, I0147, I0148, I0155, I0168, I0266, I0432, I0435, I0436, I0443, I0458, I0464, I0471, I0501, I0504, I0505, I0507, I0509, I0513, F2959, F3389, F3390, F3393, F3410, F3414, O0181, O0184, O0217, O0220, O0223, O0224, E03263, E03265, E03623, E03626, E03628, E03629]
keywords: [constant prefix, causal attention, energy switch, shared initialization, outlier, RMSNorm, one-token proof, fixed workload]
---

# Can a very short initial run remove an exceptional proof path?

[E03265](../events.md#L3265) left prefix sharing on hold. The trie of 64 supplied histories had only 211 fewer positions than the 22956 original positions. [O0224](../observations/O0224-norm-history.md) gives another measure. Each of two rare energy events occurred a multiple of 64 times under every attention variant. Even a single cached position could remove an entire stratum of exceptional operations while saving little common arithmetic.

## A constant-token run

Take the maximal initial run of identical token IDs among the model inputs. Assume a position-independent embedding, a deterministic pointwise update and causal heads. In one layer each head coordinate v depends only on its state. The masks, query, key, score, rotary angles and weights may all depend on position. Suppose every row has positive integer mass R and returns nearest to Σwᵢvᵢ/R with Σwᵢ=R. Then equal inputs give an equal output, including at signed or zero values. Induct over layers. The same argument applies if a later fused map consumes the mass-normalized linear combination exactly.

[F3465–F3467](../Akita/PrefixEnergy.lean) give the integer mean, the induction and a projection of repeats. These statements also allow a different mass for each head and query. Validate the actual rounding convention and its domain. A reciprocal approximation, a position-dependent value, a changing recurrent state, position-dependent embedding or an update depending on scores outside this mean may invalidate reuse. No conclusion about the hybrid layers follows.

Authenticate the initial computation for the specific model, rule and first token. One can prove it as part of the request or reuse a checked record. Retain the prefix in the request. Supply every required prediction even inside the run. When a query in a later position sees the prefix, retain every key with its actual position and every weight in the denominator. Prefix values can be aggregated with the sum of their weights. Project rotated keys at their actual angles from a common pre-rotation read. Pay for the record, its verification and binding to the model and query transcript. A check on a partial domain such as a bounded gap remains necessary unless totality follows independently or a total fallback is part of the specified arithmetic.

## The rest of the computation

First lift all recomposed states and energies with the [preliminary bound](I0504-block-filter.md) and [energy guard](I0505-energy-guard.md). If every suffix row has S≤1578516837212, the [nonadjacent switch](I0501-norm-history.md) uses its plain branch everywhere on that suffix, as does the dense switch. At q=65536 both corresponding rules of [I0509](I0509-reverse-scale.md) need no displacements. This condition is separate from behavior of the rank-one choices. [F3468–F3469](../Akita/PrefixEnergy.lean) show that |X|≤1256390 and that an update between two such rows has magnitude at most 2512780. Thus no edge endpoint check is needed there. In this argument a step is between layers at one position.

An honest canonical high digit fits [−19,19]. A smaller alphabet can be bound independently at the source when all code consumers use the recomposed state. The energy bound alone does not enforce a unique physical split. A common membership test for the signed high digits still needs a charged proof or public directory. Keep the [fallback path](I0513-bounded-scale.md) or earlier switch for every exceptional suffix row. It cannot be selected by an unverified directory or by assuming future requests behave like this panel.

See [axiom output](../../bench/akita-opening-chain/results/prefix-energy/axioms.log). Compare actual occurrence, disclosure, projection and registration work before replacing the current construction.

The [ten original traces](../observations/O0226-prefix-energy.md) localize every observed exception of both slope tests and the energy guard to 11 initial positions. The high channel support remains substantial. Reconsider its bounds independently of the integer quotient.

In the [propagated switch check](../observations/O0229-prefix-switch.md) the same initial position accounts for all 3200 or 3264 corrected rows in each affected family. The [centered response](I0516-centered-lanes.md) compares the contribution of these initial rows to honest filter failures.

The [propagated denominator comparison](../observations/O0231-scale-history.md) extends the attribution to four rules that operate directly on recomposed X. The simple rank-one rules retain many wide or short rows beyond the isolated orbit. A prefix optimization and the choice of arithmetic interact.
