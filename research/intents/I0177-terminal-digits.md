---
id: I0177
from: [I0001, I0073, I0098, I0115, I0117, I0123, I0124, I0127, I0143, I0155, I0174, I0176, F0406, F0458, F0459, F0460, F0968, F0992, O0038, O0039]
keywords: [Q10, Akita, digit plane, verifier memory, terminal coefficients, affine index, carry, less than, equality polynomial, octal]
---

# Can a verifier evaluate the digit coefficients without allocating the tables?

[O0039](../observations/O0039-digit-peak.md) identifies a second independent memory peak. On the paired path the verifier only uses the public digit tables at the terminal. The time point x is known at entry. The final plane point y is sampled during the reduction. Can the verifier wait for y and evaluate all the terminal coefficients without constructing three long extension vectors?

## Earlier methods

[FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L824-L851) factors the terminal read by index groups, shifted local coordinates and padding. [Jolt's equality-plus-one](https://github.com/a16z/jolt/blob/25d87ba68bde9f4a85ac986f5487b2e7b7db2699/crates/jolt-poly/src/eq_plus_one.rs#L1-L60) tracks the effect of a binary increment. [Jolt's EQ optimizations](https://jolt.a16zcrypto.com/how/optimizations/eq.html) exploit factorization across bits. In the present layout a stride is odd, a word can straddle two Akita polynomials, and the first predicted token uses time prompt−1. [The panel result](I0123-panels.md) rules out silently resetting time weights inside a panel.

## The paired format

A run has length L in {3,5,9} digits per word and starts at absolute plane h. A time i in [a,b) and a digit k in [0,L) contribute to the absolute address

    v = h + L(i−a) + k.

The destination polynomial is ⌊v/16384⌋ and the plane index is v mod 16384. Its low coefficient is the signed operation tag times 8ᵏ times eq(x,i). Accumulate this coefficient times eq(y,v mod 16384). Keep the winner correction separately, using the original channel weight and tag at the winning labelled position. The channel projection multiplies only the ordinary low coefficient. Quadratic padding starts at the first unused absolute plane, even in the middle of the last polynomial. The offset term vanishes for paired words. Use explicit selected rows for the cover whose representative times are irregular.

## Bounded carries

Set h′ = h − La using the original absolute origin. To sum over i < B, initialize a vector of carry masses with 8ᵏ in state k and borrow zero. At bit j of i choose b in {0,1}. With incoming carry c set t = c + Lb + bit(h′,j). Multiply by the time weight at b and the plane weight at t mod 2. Send the contribution to carry ⌊t/2⌋, keeping the borrow of i−B separately. The carry never exceeds L. After the time bits, use the high bits of h′ plus the final carry to select the remaining plane bits and the correct polynomial. For B = 2^q include the entire domain. Subtract the two prefix results for [a,b). Equal low origins, strides and bounds permit reusing the carry masses. No coordinate division is needed.

Use direct summation as an independent oracle at random, Boolean and zero coordinates, including a split word and a split time interval. On real proofs compare every terminal coefficient before the final scalar equation. Hold all proof bytes, the channel and the original points fixed. Measure on both public-matrix paths. This question does not change inference, introduce new claims or eliminate the prover's need to generate round messages.

## Result

[O0044](../observations/O0044-verifier-peaks.md) compares the digit reader with the dense fold, including the effect on peak memory with two different public matrix readers. [The full rows](../../bench/akita-opening-chain/results/public-pages/reader.csv) retain audit processes and repeated timings separately.
