---
id: O0041
from: [I0164, I0169, I0171, I0172, I0175, F0989, F0990, O0034, O0040]
keywords: [Qwen3-0.6B, memory lifetime, scalar products, early release, physical footprint, GKR, Akita opening]
---

# The peak preceded the largest scalar product trees

In the [initial check](../../bench/akita-opening-chain/results/checkpoint/first.csv) on the Q10 p1001 prefix, the two-opening `split` run reached a process peak of 5,594,727,040 B during the digit reduction. The largest live footprint sampled just after constructing an individual range tree was 4,709,681,920 B. For wiki00, with one prediction, the corresponding figures were 4,751,720,000 B and 4,461,594,176 B. These are sampled physical footprints, including allocations unrelated to the trees. A difference between two samples is not a guaranteed amount of free memory.

The run used four Rayon workers, Metal and host arithmetic with `AKITA_HOLD=check`, alongside an offline catalog search. Use these figures to locate memory peaks only. For both requests the range code kept twelve depth-26 trees separate and combined just the shorter products. For the [current implementation](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) the largest tree allocates 2²⁶ short words plus 2²⁶−2 extension elements for all pair products and higher levels. Doubling its leaf count without changing its storage strategy adds 1,207,959,552 B of live payload at that point. That exceeds the measured gap on both requests.
