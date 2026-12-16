---
id: I0538
from: [I0001, I0147, I0216, I0268, I0270, I0368, I0442, I0480, I0493, I0496, I0497, I0512, I0514, I0527, I0537, F1737, F1749, F3283, F3365, F3366, F3367, F3368, F3369, F3374, F3375, F3608, F3609, O0194, O0208, O0209, O0225, O0246, E03758, E03761, E03770, E03772, E03773, E03774, E03775, E03776]
keywords: [asymmetric remainder, coupled rounding, five types, sparse exception, integer interval, collision kernel, Akita, Gated DeltaNet]
---

# Do four boundary strips suffice for a single early word?

[Two translated banks](I0537-feedback-cover.md) solve exact rounding with three early coordinates. Return to the [ordered pair](I0496-short-pair.md) using one early coordinate. Make the divisors asymmetric, as for the post-write query and its innovation. Let B,A,n be positive integers with An≤B, and let D=(A+1)B, E=(n+1)B. The goal is to recognize [0,D)×[0,E) with three ordinary words x,y,z in [0,B). The middle y is early and x,z are virtual. Choices of representation can be public when disclosure is permitted. They are fixed before comparison and endpoint randomness.

## One core and four strips

| Type | First remainder R | Second remainder S |
|---|---|---|
| Core | x+A y | y+n z |
| Left | x | y+n z |
| Right | AB+x | y+n(z+1) |
| Bottom | x+A(y+1) | z |
| Top | x+A y | nB+z |

The core contains the interior [B,AB)×[B,nB). Take q=floor(R/A) and y=q−((q−S) mod n). Then y is in the word, R−Ay is between zero and An−1 and S−y is a nonnegative multiple of n below nB. The interior can be empty.

At the left edge only the top n values of S can fail the left type. The top strip accepts all of these since R<D−A. At the right edge the lowest n values fall to the bottom, which accepts R≥A. The bottom loses the left A values and the top loses the right A, each already covered. This cyclic choice of shifts works even at equality An=B. Every type stays inside the rectangle without relying on which one an honest encoder prefers.

## How much can the core cover?

For integer R,S, intersect the closed intervals

    [0,B−1],   [ceil((R−B+1)/A),floor(R/A)],   [S−n(B−1),S].

A hit is a y in the intersection congruent to S modulo n. Count all possible hits without assuming a unique y. The collision shift is (An,−n,1). Inside the word cube every triple admitting a higher z has an immediate partner, in a chain with just one maximal z. The number of distinct pairs is

    B³ − max(0,B−An) max(0,B−n) (B−1).

For A=n=255, B=65536 this recovers the old count. For A=2g−1 and n=127, 1≤g≤256 it covers the same 25+23 decisions as [the feedback rectangle](I0537-feedback-cover.md) once the four strips are included. See [F3612–F3617](../Akita/FiveStrips.lean) and the [axiom audit](../../bench/akita-opening-chain/results/five-strips/axioms.log).

## Projection and alternatives

Write L,H,U,T for the public left, right, bottom and top indicators. Check their disjointness. Test the virtual expressions

    X=R−(1−L−H)A y−H AB−U A
    Z=S−(1−U−T)y−H n−T nB.

Use the ordinary range for X and y. Test Z in n times the range except on horizontal strips, where the range is ordinary. Pay for the scaled class, authenticated counts and public mask. [A fixed tag](I0496-short-pair.md) requires base-field inputs. Otherwise use [fresh classes](I0368-tuple-classes.md). The raw coefficients of R,S remain unchanged. Another option is to divide Z by n off the horizontal strips before an ordinary test. This changes the weight applied to S. Such a mask can destroy separability of a raw read. Both options pay for the y projection and its product with the authenticated row-dependent A.

There is a third option for any miss. Take R=x+A(y+δ), S=v+n z. Supply δ∈{0,1} and v=c+Be for 0≤c<n and e∈{0,1}. The R intervals reach D−1 and the two S intervals of length nB reach E−1. This uses only the original word class, fixed raw weights and one mask on y. The public payload is 9 bits when n=127, 10 when n=255, plus the position.

As with the [larger family](I0497-pair-types.md), all quotient bounds, signed lifts, chronology and the opening reductions are separate obligations. The [fixed-input comparison](../observations/O0247-five-strips.md) tests the effect of exposing the positions. A sparse public list still determines a full vector of projection weights.
