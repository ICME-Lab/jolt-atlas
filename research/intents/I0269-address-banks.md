---
id: I0269
from: [I0001, I0106, I0154, I0171, I0230, I0239, I0254, I0257, I0258, I0264, I0266, I0268, F0058, F0732, F0871, E02187, E02189, E02190, E02191, E02192, E02193, E02194]
keywords: [Akita, address sumcheck, aligned packing, nonlinear terminal, shared evaluation, role assignment, broadcast, independent verification]
---

# Can an Akita packing coordinate replace the list of intermediate evaluations?

The [packed control](I0254-packed-trace.md) binds every application read and then proves an arbitrary linear combination. With [causal attention](I0264-causal-maverick.md) this is 294 extension elements per recipient per layer followed by fourteen quadratic rounds. At one feature and time endpoint, most of the original relation is a sum of products on a small set of roles. Which products can be checked at a common point directly?

## A general ordering rule

Connect any two roles appearing together in a monomial of the terminal on the Boolean address cube. Assign whole connected components to equally sized banks. Equivalently require an additive decomposition across banks. This sufficient test can overestimate the required components if terms cancel. A single cross-bank product already has a nonzero mixed difference on four Boolean corners. Do not replace its factors by two independent bank functions.

Pack 2ᵏ recipients into the low k address bits. For two banks put one additional bank bit above those bits. For each within-bank position j let Wⱼ(a,b) be the multilinear evaluation of the physical polynomial at the original feature and time, the request address a and bank b. The encoding is chosen before the commitment. A recipient at a Boolean address i has a previously derived target

    vᵢ = Fᵢ₀(W(i,0)) + Fᵢ₁(W(i,1)).

All coefficients from that recipient's earlier transcript stay fixed. Each F has degree at most d. For each low bit, extend the sum with a new variable in the corresponding request coordinate. The incoming value fixes the evaluation at the recipient's bit. Bind d other values per recipient using [the existing tree of paths](I0106-pair.md) and sample a common challenge. At d=2 the [difference and curvature encoding](I0154-weighted-rounds.md) also works at either bit.

Let a now be the fresh request point. Use one ordinary sumcheck round on

    (1−b)Fᵢ₀(W(a,b)) + b Fᵢ₁(W(a,b)).

Its degree is at most d+1 and the two Boolean endpoints sum to the incoming claim. At the final challenge all W have the same point. Open them by Akita. This costs kd+d+1 field elements and k+1 paths in addition to the original application rounds and final PCS. No individual value at the original bit string is required. The argument uses a point evaluation of each F after composing with the folded variables. A multilinear extension of the original products would give different intermediate values. A false scalar entering one round agrees with the fixed ideal at at most its degree many fresh uniform challenges. This does not price the Fiat–Shamir transform, opening security, hiding or other application reductions.

For several independent groups the last claim uses only the polynomials of the recipient's group. Each recipient verifies its own path at every step. The public Akita point and evaluation vector must be bound to that recipient's final claim. Preserve the request identities and root order even when two requests are equal.

## Two treatments of shorter fields

[The Q10 grouped opening](I0171-one-root.md) permits different commitments at distinct points. In an application with seven scalar routing bits per time and five blocks of 128 features, give these two shapes their own groups if the resulting schedules are cheaper. Use only their actual feature bits. A separate schedule has to be admitted by the planner.

Another option uses the original full cube. Repeat each value over every omitted coordinate. To check constancy of W(s,z) on the omitted z bits, sample independent equality points on s and z after the commitment. Add the linear discrepancy

    Σₛ,𝓏 eq(c,s) (eq(a,z)−[z=0]) W(s,z).

The family vanishes exactly for broadcasts. A fixed nonconstant array has a nonzero multilinear discrepancy since there is a Boolean point where it differs. Check all roles with independent coefficients, including independence from the original target. This charges a separate polynomial collision and an affine mixing error. No verifier assumption about the honest encoder is needed.

Use every full W in the ideal verifier expression. For an honest constant extension the routing bits disappear from the feature degree. Keep the three-degree feature wire when the other terms permit. Under a malicious broadcast the product of a feature weight, seven selector factors and two data factors can reach degree ten. Use ten in the discrepancy bound. The time degree remains at most ten for the original route. The projection at fixed low feature bits is legitimate on the repeated function. At Boolean sites the high correction on the router still uses the original block-zero mask.

## Concrete shapes and alternatives

Use three groups of eight recipients. At the address terminal, the nonlinear role dependencies are the sixteen gate pairs, sixteen down pairs, two groups of five norm triples, the selector with five selected inputs and eight routed down pairs, the routing clamp and the bit checks. Put every role touching the selector in the same bank. Bit constraints on one scalar never couple different roles. The new row arithmetic of [the variable stride](I0268-interval-stride.md) needs a separate reduction leaving direct linear trace reads.

| Address step | Evaluations sent first | Degree before bank bit | Address messages | Paths including first vector |
|---|---:|---:|---:|---:|
| Original fourteen rounds | 294 | 2 | 28 | 15 |
| No selector product | 0 | 2 | 9 | 4 |
| Routing included | 0 | 9 | 37 | 4 |
| Seven routing values fixed first | 7 | 2 | 9 | 5 |

For the last choice bind seven scalar claims before their random coefficients. Substitute them into all selector calculations and add the seven discrepancies to the same address equation. A fixed false projected bit leaves at most one successful value of its coefficient. This concerns communication and degree. Sending fewer evaluations does not establish privacy. Price the final group evaluation vector and the paths in each alternative.

A compact [head check](I0257-last-decision.md) could encode each 37-bit gap as three translated digits of widths 16, 16 and 5. Use three 256×1024 blocks and place the 5120 translated inputs in the remaining block. Reserve two free full low roles, one for each digit x and one for cap−x. Use caps 65535, 65535, 31 and 4094 with zero on padding. Both values must be in the original 17-bit range before the modular lift. Recompute all first-maximum coefficients, the low mask, the two-pole correction and integer reconstruction. This replaces ten binary planes by one signed plane.

Starting from 282 planes remove the two partial router planes, ten head planes and five of the complementary slack planes. Add twelve broadcasts and one head plane. The resulting 278 roles would occupy 417 polynomials with two banks of 139. One admissible grouping puts all 16 down pairs, five selected inputs, twelve router fields, sixteen gate pairs and ten norm triples in a single bank (111 roles). Fill its remaining 28 positions with singleton roles. The other terms are affine or use just one role. This is conditional accounting. A new signed catalog, a consistent embedding placement, the row proof and the entire trace verifier would have to change together.

[The formal results](../Akita/AddressBanks.lean) cover the bank identities, degree and collision steps, obstruction, copy test, small integer conditions and counts. The [axiom check](../../bench/akita-opening-chain/results/address-banks/axioms.log) concerns those statements only. [The replay](../../bench/akita-opening-chain/research/address-banks/replay.py) keeps all 294 old inputs as abstract field projections. It deliberately uses 147 positions per bank to test the nonlinear terminal independently of a new signed encoding.
