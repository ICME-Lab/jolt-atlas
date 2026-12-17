---
id: O0255
from: [I0457, I0473, I0478, I0521, I0522, I0523, I0525, I0544, I0546, I0550, I0552, F3198, F3513, F3514, F3711, F3718, F3719, F3720, F3721, F3722, F3723, F3724, F3725, O0234, O0235, O0240, O0252, E03879, E03880, E03881, E03882, E03884, E03886]
keywords: [Qwen3-0.6B, integer direction, prime ladder, weak product, signed byte, radius, envelope, frozen prefix, public correction, energy lift]
---

# Individual coordinate bounds cover every tested energy at the divisor selected on frozen histories

Use the 8462 positions and 57 stages of the [historic Q10 replay](O0234-discrete-radius.md). Multiply each integer history by 2²⁴, use ε=4295·2⁴⁶, R=8192, L=8209 and the [same score](../intents/I0521-discrete-radius.md). Allow divisors with all prime factors at least 37 and 5 modulo 8 below 2²⁴. Above that threshold keep just the primes. Starting at predecessor 65536 choose the next admissible d with d−a≥ceil(a/65535), stopping at the first d≥2³⁵. None of these changes feeds a new projection into a subsequent history here.

## Density and directions

Of 616489 steps, 29417 are composite and 16374 miss 16384(d−a)<a. Using just primes gives 602561 steps and 17041 misses. Both worst gaps go from 93253 to 93493. All steps with a≥2²³ pass. Of the sampled rows, 5773 select a composite, 302041 select d>2²⁶ and 2055 miss the spacing condition. All misses occur at stage zero. The selected d range is 793813 through 17241653381. There are 38642 second trials, four predecessor corrections and no score window escapes.

The RMS Euclidean error of H/8192 compared to the normalized original pre-gain vector is 0.00112742 with maximum 0.00140365. The earlier ladder on a different common scale gave 0.00112745 and 0.00140382. Agreement at this level says little about quality after a complete forward pass. With A=RN(H/61) there are 550 entries outside a signed byte. Each equals +133 at channel 35. This is a count of occurrences including repeated inputs.

## Independent headroom test

Price a proposed registration at E=22 with four times each update in the score. Use the original BF16 model, rounded V, nonnegative mass 2¹⁰, Q12 O, raw Q18 Gate and two Up and Down digits at base exponent eight and radix 61. The model provides a bound Uᵢ on each coordinate of that update. See the [calculation](../../bench/akita-opening-chain/research/factor-direction/README.md). At the next row compare

    d_prev(L+16)+‖U‖₂ ≤ (2³²−17)d.

The previous direction radius and rounding residual imply the first term bounds the norm of the previous prefix. With the current nearest rounding this condition makes the true integer direction norm at most 2³²−1. Its square is below 2⁶⁴−59. As a control replace ‖U‖₂ by 32 max U. That misses 5199 of the 482334 rows, including 5181 at the last stage. The actual vector bound misses none. The largest ratio of ‖U‖₂ to the available radius is 0.450066.

For the [divisibility test](../intents/I0552-factor-direction.md) use the previous radius plus max U and 31d. With K=62 and B=1081311+8K the largest total is 9820191694674161135, below P. The independent multiplier coefficient premise, a valid short product on each full word and any public correction are required. These tests pair bounds for a proposed rule with divisors of the old histories. They do not establish those bounds on a new trajectory, or extraction, lookup, proof time, quality or coverage on other inputs.

[Step bands](../../bench/akita-opening-chain/results/factor-direction/ladder.csv) · [registration](../../bench/akita-opening-chain/results/factor-direction/caps.csv) · [per case](../../bench/akita-opening-chain/results/factor-direction/stages.csv) · [pooled stages](../../bench/akita-opening-chain/results/factor-direction/summary.csv) · [byte exceptions](../../bench/akita-opening-chain/results/factor-direction/exceptions.csv)
