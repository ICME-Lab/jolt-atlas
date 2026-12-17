---
id: O0317
from: [I0165, I0170, I0419, I0561, I0562, I0580, I0611, F4128, F4129, F4130, F4131, F4132, F4133, F4134, F4135, F4136, F4137, F4138, F4139, F4140, F4141, F4142, F4143, F4144, F4145, F4146, F4147, F4148, F4149, F4150, F4151, O0029, O0036, O0262, O0316, E04322, E04323, E04325, E04327, E04328, E04329, E04334, E04335, E04336, E04337, E04338, E04339, E04340, E04341]
keywords: [Qwen3-0.6B, QK norm, hidden root, rotation guard, range budget, centered attention, mass deficit, communication]
---

# An exact hidden row fits the existing trace and range capacities

This is arithmetic and shape accounting for a candidate protocol. No new Akita packet is measured here. Its [visible targets](O0316-public-prefix.md) account for 10,092,544 bytes on the strict 1024-position example before any incremental proofs. Keep the current fixed-point function.

## A guard can change roles

Write B = 65536, N for the rotary numerator and o for the signed output. Set

    y = N + floor(d/2) − d o
    l = y − c h.

The current layout checks o, h, l and two complements. At an interior d = B+cq the second low test repeats the first. At a direct 0 < d < B, c = q = 0 and h has no effect. Keep o, h, l and one guard. Select l+B−d when direct and h+B−q−1 otherwise. [F4128–F4131](../Akita/RotationGuard.lean) include both directions of the interval condition, the modular lift under explicit bounds, and the affine projection for known selectors. Removing one check over 84 planes releases 84·1024 range words per position.

## An implicit exact root

For input energy S, let h be the floor root of 32S+4295. Here h is a row scalar, distinct from the high word above. Assign four unsigned limbs for the two nonnegative distances

    A = 32S+4295−h²,    C = (h+1)²−1−32S−4295.
    H = A+C,            z = 64H.

Use the four bits of k ∈ [0,15] to obtain q = 2ᵏ−1 and s = [k=0]. With B as above check the lower and upper band differences in two limbs each

    L = 128H−(q+1−s)(B−1)−2(1−s)
    U = (q+1)(B−1)+1−s−64H.

First lift these affine expressions with H < 2³³. This establishes H < 2²⁵ before lifting H²+4A = 128S+17180, conditional on S < 2⁵³. Reduction modulo four then forces H even. [RootBySlacks](../Akita/RootBySlacks.lean) recovers the exact root H/2. No parity check or root limbs are needed.

Use three further range words b, r and 2q−1+s−r. Require sb=0 and r=(1−s)(B−z)+q(2b+1−s). Then c=2b+1−s, d=z+r and 2 floor(d/2)=d−1+s. At z=B the lower equality is intentional. Later prior endpoints are odd. [BandCode](../Akita/BandCode.lean) and [HeadWitness](../Akita/HeadWitness.lean) link the shaped rule, the low and high tests, and every rotary division. Both endpoints of all [180416 bins](../../bench/akita-opening-chain/results/qwen3-packet/intervals.csv) agreed with the [earlier directory](O0262-head-directory.md) including 447 direct bins, through S = 8795825637225. Maximum bin width is 536854560. A one-word distance would miss part of this interval.

## Put both attention slacks in the trace

In each causal row let e be the chosen mass and f its immediate predecessor. The [pinned table](../../bench/akita-opening-chain/results/qwen3-packet/increments.csv) satisfies 1949(f−e−1) ≤ e at every supported address, including its sentinel. At a crossing, the two nonnegative slacks 4096−Σe and Σf−4097 sum to at most n+1 for n active keys. [CenteredMass](../Akita/CenteredMass.lean) proves this, their modular recovery, the unchanged integer update, the omitted z² coefficient and the final transpose. Use 4096 Vₜ + Σ eₖ(Vₖ−Vₜ). The existing causal suffix loses each row sum times its own time weight. Update the first coefficient with the predecessor-weighted difference too. Preserve the constant membership guard and bind both slack columns before drawing the tags.

## Counts and open obligations

Every time position has 672 head rows and 448 attention rows. The 11 head words and four attention words (two shift limbs and both slacks) total 9184 memberships. For the early trace use eight numeric head words (four limbs of the two square distances, two upper limbs of band differences, b and r), four Boolean coordinates, and two optional aliases q,s enforced algebraically. Include the four attention words. These 11200 cells fit eleven 1024-wide planes. Separate planes per word avoid cross-head scattering.

| Layout at T=1024 | Active range planes | Padded range | Early trace planes | Padded trace |
|---|---:|---:|---:|---:|
| Existing | 1021 | 1024 | 451 | 512 |
| Guard only | 937 | 960 | 451 | 512 |
| Packed row columns | 946 | 960 | 462 | 512 |
| One plane per column | 952 | 960 | 469 | 512 |

The [range count](../../bench/akita-opening-chain/results/qwen3-packet/shapes.csv) follows the grouping rule of the reader with a shorter final tree. At T≤512 the same alternatives leave the padded leaf count unchanged. At T=1024 the 64-plane difference saves 67,108,864 padded leaves. Neither implementation time nor soundness follows from this comparison.

The candidate needs authenticated aliases, bit constraints, row squares, the connection from S to the existing common moment and all products of hidden row coefficients with virtual residuals. Reusing the affine read for public d without charging those products would be incorrect. Treat unused slots, the direct selector, centered value terms, the order of messages and new Fiat–Shamir domains explicitly. The [test scripts](../../bench/akita-opening-chain/research/qwen3-packet/README.md) check the registration, intervals and capacities, independent of any GPU implementation.
