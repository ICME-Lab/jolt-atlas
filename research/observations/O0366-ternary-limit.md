---
id: O0366
from: [I0608, I0644, I0673, I0687, I0688, I0689, F4091, F4800, F4804, F4810, F4811, F4814, F4818, F4820, F4821, F4822, F4823, E04873, E04874]
keywords: [ternary accumulator, signed register, Cauchy bound, exact partial sum, synthetic directions, support sweep]
---

# Where the exact ternary criterion changes a bit width

Run `python3 -B analysis/transfer/ternary_support.py` in the research directory. The [script](../analysis/transfer/ternary_support.py) uses integer arithmetic only. Every coordinate step is one. The input to the ratio rule is unrestricted. No model, corpus or device is involved.

For n=1 through 4 take each target energy from 1 through 12 and also 1/2, 13/4 and 17/3. Enumerate the [signed shell](../intents/I0687-ratio-shell.md). Check the inverse integer input and scale of each of the 10,879 resulting words across these domains. For all 1,800 ternary columns across the domains, take extrema of the full sum and of sums with only positive or only negative products retained. Compare to the two magnitude formulas and to [the common price](../intents/I0689-ternary-limit.md) for each integer M from 1 to 16, including nonbinary capacities. All 28,800 signed decisions agree. This is a finite check conditional on the shell characterization.

## Unit-step output with A=n b²

For the dimension-only calculations write K(A,d) for the largest mass on d unit-reward slots at integer triangular budget A. Set j=⌊(1+√(1+4⌊A/d⌋))/2⌋ for d>0. Balanced filling gives K=dj+⌊(A−dj(j−1))/(2j)⌋. The empty support gives zero. For d positive coefficients, the upper extent is K(A,d), the negative extent K(A−1,d). With a positive and d−a negative coefficients the upper extent is max(K(A−1,d),K(A,a)). Exchange signs for the lower extent.

At n=1024, b=256 and full positive support, the signed extents are −262655 and 262656. Compare two sufficient upper bounds for d positive entries. Independent coordinates give d K(A,1). The row energy satisfies S≤A+K(A,n), giving ⌊√(d(A+K(A,n)))⌋ by Cauchy. This uses the non-strict shell of the current rule. The table counts distinct nonempty support sizes d≤n for which the exact test saves at least one binary signed bit over each bound. The last column counts those where introducing a negative sign improves the all-positive bit width.

| n | b | Over independent coordinates | Over energy | Sign-sensitive |
|---:|---:|---:|---:|---:|
| 8 | 1 | 4 | 1 | 1 |
| 1024 | 1 | 1023 | 206 | 1 |
| 1024 | 8 | 1023 | 29 | 0 |
| 1024 | 256 | 1023 | 0 | 0 |
| 2560 | 256 | 2558 | 1 | 0 |
| 1024 | 1024 | 1023 | 0 | 0 |

At n=1024, b=256, M=131072, the box allows 15 positive entries and both other tests allow 255. For n=2560 and b=256 the one difference is d=1633 at M=524288. At n=8, b=1, M=8, d=4, an all-positive column can reach 8 and a single negative entry restores safety. No frequency model for the support sizes or measured throughput is assumed.
