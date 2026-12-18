---
id: I0702
from: [I0001, I0310, I0375, I0569, I0658, I0684, I0697, I0700, I0701, F2181, F3836, F5045, F5046, F5053, F5059, F5062, O0358, O0371, O0372, E04978, E04979, E04981, E04984]
keywords: [affine dictionary, fixed lookup, triangular witness, independent probes, word functions, signed normalization, coupled residual]
---

# What is the affine price of the octal reader?

The [positional obstruction](I0700-common-radices.md) charges an ordered digit partition under one sufficient bound. Instead fix the [actual decoding maps](I0701-octal-reader.md) on their full domains and allow completely arbitrary functions of a word. A field constant and the address are free. Additional evaluations must come from a fixed collection used across row plans. The affine coefficients may depend on the plan and on which output is requested.

Can the counts four for u, five for w and eight when sharing the collection be improved? Turn [the nine-axis probes](../observations/O0371-octal-reader.md) into a Lean certificate. Specify what is required of the public plan and of the field. A different encoding or restriction to honest addresses may produce a different answer.

## Exact minima

[Theorem F5097](../Akita/ProbeExact.lean) proves the three least sizes over any field with 2≠0. Use all 65536 addresses on each axis, fixing the other at zero. Require both top and direction for the same plan on that axis. Even the following small family suffices to impose the lower bounds.

* Take the exact ratio a/b in the [specified band](../Akita/ProbeScale.lean), reduced with b a positive divisor of 8192. Set m to the least integer ≥2 with b≤2^m. These are genuine scales. The input with first coordinate a(8192/b) and zeros elsewhere takes direction 8192 on that axis. The approximation test with order 16383 forces the reduced pair, and a plan at this m exists.
* Choose any admissible shifts and inverse at that width, even independently for each axis. Removing a times direction from b times top leaves the same [residual](../Akita/ProbeSlices.lean) for every such plan.
* Anchor at address zero. The triangular minors in [F5072–F5074](../Akita/ProbePrice.lean) have nonzero pivots that are signed powers of two. [F5065](../Akita/AffineProbes.lean) reuses [F3836](../Akita/SupportRank.lean) to allow arbitrary scalar functions of the word.

| Required role | Anchored probes in elimination order | Extra functions |
|---|---|---|
| First | 4096, 512, 64, 8, 1 | 4 |
| Second | 8, 65528, 65520, 2, 1, 4 | 5 |
| Both | 4096, 512, 64, 8, 65528, 65520, 2, 1, 4 | 8 |

The free address accounts for one dimension. The hypothesis charges a common collection across scales. These minima need not apply to a revised code, only the addresses actually used, a particular linear combination, or joint nonlinear operations. A shared dictionary still has two evaluation positions.

## An integer upper bound

[F5094](../Akita/ProbePair.lean) applies to the full rectangle, any plan including nonzero approximation error and any integer combination of the two outputs. It gives integer coefficients. Consequently each representation can also be reduced in fields where direct division of the [cleared expression](../Akita/OctalAffine.lean) would fail. Use the following functions of an address x.

| Role | Floor quotients of x by | Additional indicators |
|---|---|---|
| First | 8, 64, 512, 4096 | None |
| Second | 2, 4, 8 | ⌊x/8⌋ equal to 8190 or 8191, one each |
| Both | 2, 4, 8, 64, 512, 4096 | Both |

Take the integer elimination idea of [F1907](../Akita/FourRouter.lean) in the other direction. Given a rational representation of an integer function, samples at 0 and 1 recover the bias and address coefficient. Sample at each divisor in order, then at 65520 and 65528 if the indicators occur. At each step the next function equals one and every later function vanishes. Subtract the known terms to get the next coefficient over the integers. [F5085–F5087](../Akita/ProbeIntegral.lean) need only this sample structure. [F5091](../Akita/ProbeKeys.lean) checks all three dictionaries.

The two slices suffice since the mixed difference on every rectangle with one vertex at the origin vanishes by F5092. The coefficient extraction needs at most ten samples on an axis, independent of its 65536 addresses. The bound counts samples of the specified decoder. It does not estimate coefficient sizes, opened values, Akita authentication work or proving time. Sharpness in characteristic two remains separate.
