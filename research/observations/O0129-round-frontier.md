---
id: O0129
from: [I0001, I0144, I0183, I0254, I0256, I0264, I0266, I0268, I0337, I0346, I0348, I0349, I0353, I0354, I0355, I0356, I0357, F2430, F2462, F2466, F2472, F2477, O0110, O0111, O0128, E02636, E02637, E02638, E02639]
keywords: [rounding, sparse histogram, scalar product, fractions, Akita, Q10, clipped attention, address checks, shared batches, tradeoff]
---

# The relative cost of the rounding tables changes across populations

The [screen](../../bench/akita-opening-chain/research/round-frontier/README.md) compares [the same rounding task](../intents/I0357-round-frontier.md) with several conditional layouts. It covers 38 populations and [4460 layouts](../../bench/akita-opening-chain/results/round-frontier/layouts.csv). The clipped cohorts C1 through C24 have 40 heads, 1024 rows per head per slot and 128 channels per row. They assume a common table and use full denominator capacity. Q1024 has 448 heads of 1024 positions and full Q10 capacity. These are arithmetic populations. The existing H100 proof used a different layout.

## Full clipped capacity

Below are [selected sizes](../../bench/akita-opening-chain/results/round-frontier/selected.csv) in bytes before padding. The last column counts multiplications at live upward merges for one point under I0357, including the row numerator scaling in the power calculation. It excludes the cost of forming digits, high-degree factors, power weights, roots raised to integer powers, table-side linear checks, all downward reductions and the surrounding proof. The control and stride omit their shared histogram and associated work.

| Layout | C1 bytes | C24 bytes | C24 upward products |
|---|---:|---:|---:|
| Channel control | 20971520 | 503316480 | 503316479 |
| Stride | 11223040 | 269352960 | 259522559 |
| Power | 84000768 | 85884928 | 258539514 |
| Unit fractions | 16859136 | 18743296 | 507248637 |
| Dense binary | 201408512 | 236847104 | 371064803 |
| Fixed list, binary | 27521068 | 68243500 | 290725856 |
| Fixed list, radix 4 | 19132460 | 39569448 | 273416676 |
| Fixed list, radix 16 | 11198504 | 22792232 | 265028070 |

For the fixed-list entries minimize early bytes at that radix. The smallest number of clipped slots where the padded half-slack layout beats the padded stride source is 5 for binary, 3 for radix 4 and 2 for radix 16. For powers this happens at 8. The counts of upward products for the three list layouts stay above the optimistic stride column at all 24 batch sizes. Powers have fewer such products by only about 0.38% at C24. No timings or proof-size conclusions follow from this arithmetic.

At C24, two hexadecimal digits and four quaternary digits both use a list of 990720 addresses. Their degree in an individual table digit is 15 and 3 respectively. [The signed catalog plans](../../bench/akita-opening-chain/results/round-frontier/plans.csv) use 11 and 19 planes respectively. Powers have three commitment times occupying 9, 32 and 1 planes. The estimated commitment and opening bytes alone are 76139, 76255 and 226150 respectively.

## Where the actual values matter

The [trace caps](../../bench/akita-opening-chain/results/round-frontier/caps.csv) use 4032 recorded Q10 head summaries and two clipped high-byte histograms. The nine Q10 maxima of Z range from 2190 to 17580. For p1024, the largest half slack is 15052. A 16384-entry table suffices on that particular input. The two retained clipped examples give half-slack size bounds of 2359296 and 163840, and upper bounds on Z of 3871743 and 287743. They come from different layers and slots. They do not characterize every layer.

In signed 2²⁰-word planes the full Q1024 layout takes four planes with dense binary counts, two with binary or quaternary lists and one with a hexadecimal list. All four fit a single plane on p1024 at the smaller capacity. The dense binary arrangement there has simpler leaves and needs no list proof. It should remain a competitor despite its higher raw word count. The [existing Q10 sparse carries](../intents/I0183-slack-carries.md) are also an important control.

The [audit](../../bench/akita-opening-chain/results/round-frontier/audit.log) recomputed the sizes, selection and 48 plans, and checked 313712 small anchored decompositions and 74184 signed rounding cases. The comparison presupposes the stated integer and cryptographic conditions, including early binding, separate list membership and the correctness of any shared endpoints.
