---
id: I0118
from: [I0001, I0092, I0093, I0094, I0104, I0115, I0116, I0117, F0226, F0227, F0228, F0399, F0402]
keywords: [SwiGLU gate, evaluation at infinity, ninth finite difference, integer grid, Metal, sumcheck]
---

# Can we keep the evaluation points small for the first gate check?

In [phase measurements](I0116-profile.md) the first round of H alone took about 1 second. Adding 4 to each digit in Akita’s signed 3-bit tables gives small integers. Range checks already use separate histograms, so in this round we can separate gate polynomial computation from weighting by field challenges.

[Dao et al. §2](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=4) treat evaluation at infinity as the leading coefficient. Using small values for early computations is also known. We ask which digits determine the leading coefficient for this encoding and how narrow the integers can be for the remaining evaluations.

## The degree-9 term

Write X for the first of the 18 axes in the [original check](I0094-mlp.md). Each input slope is the difference between adjacent columns, denoted by prefixing Δ. Let s be the sign, k a five-valued segment index, j a binary branch, U the up projection and D the down coefficient. Set T to k(k−1)(k−2)(k−3)/24.

Once range checks are separate, only −D s² T j U in D × activation × U reaches degree 9. Multiplying the leading coefficient by 24 gives

```
−(Δs)² (Δk)⁴ Δj ΔU ΔD
```

If any of Δs, Δk, Δj or ΔU vanishes, we can skip this product. Among 1,179,648 actual pairs, only 114,691 Japanese and 114,480 English pairs met all 4 nonzero conditions. These are upper bounds before multiplying by ΔD. This reasoning excludes range terms weighted by SwiGLU equality factors.

## A small grid

We cannot evaluate all points 0 and 2–9 in 32 bits. Enumerating legal endpoints of k and j gives 2,168,357,376 for the reference value expression alone. Instead use 9 points from −3 to 5 and the leading coefficient. The ninth finite difference is constant at 9!/24=15,120 times the product above, allowing recovery of the 4 points from 6 to 9. Keep messages to the original verifier, challenge order and opening points unchanged.

Derive integer bounds from all digits allowed by range checks. Even incorrect in-range witnesses must avoid overflow. From round 2 onward, extension-field challenges have already been applied, so the integer assumptions no longer apply directly.

## Checks on the same proof

[Lean F0416–F0430](../Akita/SmallGrid.lean) use the [degree of each term](../Akita/GateFold.lean) to examine the leading coefficient, constant ninth finite difference, integer widths and conditions for exact integer division. Segment and branch endpoints lie in 0–4 and 0–1 respectively. On the new grid k stays in −16 to 20 and j in −4 to 5. The maximum absolute reference value is 98,854,720. Use signed 32-bit integers for the integer parts of the gate, width, congruence conditions and leading coefficient. Use signed 64-bit integers for the product of activation and up projection. From the first round compute down coefficients, weighting by other challenges and sums in the extension field. Lean does not cover machine code or correctness of the entire GPU implementation.

[Metal](../../bench/akita-opening-chain/research/qwen-fold/gate.metal) forms H partial sums in rounds 1–10 and the [prover](../../bench/akita-opening-chain/research/qwen-fold/gates.rs) converts them back to the original 9 points. Octal and narrow range checks for the first 2 rounds retain the existing histograms. Round 3 computes 21 H ranges directly and was also checked against the existing moment method. Rounds 4–10 use the same 21 checks. Row mixing starts in round 11, where the original procedure resumes.

Across standalone Japanese and English requests and both sides of a joint pair, 360 samples over 40 rounds matched the original. The first integer grid also matched extension-field computation on the same GPU. The unchanged independent verifier accepted all 4 cases. We also checked regeneration at depths 2 and 10, 13 incorrect witnesses and an alternative valid zero encoding. Two rejections involving out-of-range inputs occurred in prover input checks.

## Measurements

For [phases](../../bench/akita-opening-chain/results/qwen3-fold/gate-phases.csv), [rounds](../../bench/akita-opening-chain/results/qwen3-fold/gate-rounds.csv) and [GPU timings](../../bench/akita-opening-chain/results/qwen3-fold/gate-grids.csv) we fixed the fastest I0117 configuration and varied only the H method. Each method appeared once per execution position. All 18 cases across 9 M3 Pro processes with 2 requests each matched the reference verification material. Post-registration time includes reading, challenge and proof generation and writing. It excludes trace generation, registration and verification.

| H method | Japanese ms | English ms | All H rounds ms | Process peak B |
| --- | ---: | ---: | ---: | ---: |
| Original checks | 4,409.273 | 4,314.642 | 2,997.300 | 1,581,093,760 |
| GPU extension field throughout | 1,769.346 | 1,672.721 | 394.308 | 1,602,540,416 |
| GPU integer grid in the first round only | 1,661.457 | 1,554.843 | 277.939 | 1,601,262,656 |

Language and process figures are medians of 3 runs and H figures are medians of 6 across both languages. The initial GPU interval fell from 138.707 to 22.504 ms. The integer grid evaluates one more point, but about 90% of pairs can skip the product at the 10th point. The comparison combines effects of arithmetic width, evaluation points and early exit. Rounds 2 and 3 remained nearly unchanged at about 75 and 76 ms respectively. Median summed GPU time across 10 rounds fell from 373.882 to 257.419 ms. The table includes host preparation, transfers and the remaining 8 rounds.

D messages moved from 135 to 99 ms despite a fixed procedure. We could not isolate differences in GPU activity. Peak memory rose about 1.3% over the original checks. Post-registration opening still takes 558 ms and weight messages 100 ms. All comparisons use the same M3 Pro.
