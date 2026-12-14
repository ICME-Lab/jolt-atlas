---
id: I0123
from: [I0001, I0084, I0090, I0091, I0098, I0099, I0103, I0104, I0111, I0115, I0119, I0121, I0122, F0186, F0212, F0213, F0214, F0215, F0431, F0440]
keywords: [causal sequences, gate panels, position equality polynomial, shared down projection, Akita batching, long context]
---

# Do long causal sequence proofs need a weight check every 27 positions?

[FlashProve’s measurement conditions](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md) include prefill over 1,024 positions and checking a fixed response at multiple positions. [Carrying state across intervals](https://github.com/anthropics/FlashProve/blob/main/docs/protocol.md) enables gradual release of committed traces. [Sable](https://arxiv.org/pdf/2611.14083#page=38) also shows that sharing opportunities and causal score costs vary when processing the same position count in one request or several. Recursive individual delivery in [zk-Sable](https://arxiv.org/abs/2612.01392) concerns multiple users. Here we first address one long inference. [Bits Under ZK-LLM](https://arxiv.org/abs/2609.36437) also discusses how precision choices affect cost. We study changing record layout while preserving identical integer inference.

## What to partition into panels

The standalone [6-table check](I0115-paired-limbs.md) stops at 27 positions because each gate table has 256×3=768 rows and one position consumes 28 layers’ worth. Each set of 27 positions can use a separate 3 tables for layer gates and top digits. Call this one panel. Concatenate low digits across positions and store them in an order minimizing gaps. Only positions with generated labels require full vocabulary checks.

Position weighting needs care. Restarting the same coefficient sequence in each panel can let two errors in the same channel 27 rows apart always cancel. First determine the position equality polynomial across the full sequence and slice out contiguous portions for each panel. Fix weights, digits and public intermediate values before all tags. Use separate range challenges per digit table and gate challenges per check in each table.

## What to share

Keep processing order across 28 layers, causal Attention, past K and V, absolute positions and residuals in one sequence. Never reset at panel boundaries. Each row-reduced W tile is common to all positions, so the [114 input vectors](I0119-weight-basis.md) are independent of length. Send the 84 down values after the first 10 rounds just once. Every panel uses the same values and the verifier binds them only once in the following 4 rounds. Bind gate table evaluations from 18 rounds for every panel.

To meet [Akita grouping conditions](https://github.com/LayerZero-Labs/akita/blob/main/book/src/how/proving/proving.md), evaluate every digit table at the same point in 24 variables. Avoid revealing challenges early. Sum contributions from all tables each round before obtaining the next challenge. Whether two groups suffice, one for 36 weight tables and one for all digits, also depends on registration checks.

## Justification and conditions

[Lean F0458–F0469](../Akita/Panels.lean) show equality between the original sum and the sum partitioned into 27-row groups, a unique address per position and conditions for distinguishing errors. When length is not divisible by 27, put only remaining actual data in the last panel. When using a short sequence with a large plan, give even empty panels legal digits and independent checks and zero their inference coefficients.

Use distinct binary addresses across all positions. Let eᵢ be the error at position i and χ the equality polynomial. Then Σᵢ χ(r,i)eᵢ equals eₖ when r is the binary representation of k, so any nonzero error prevents an identically zero polynomial. Reassigning the same addresses per panel makes +1 and −1 errors cancel identically. This property assumes errors fixed before challenge sampling. The degree bound in [F0175](../Akita/Tagged.lean) and security including adaptive rounding and the full Fiat–Shamir transform are separate issues.

Let a be the sum of down coefficients across panels, w the correct reduced value and z the claimed value. Sampling fresh coefficients ρ after the claim gives the following residual from one check.

```
a·z + ρ·(w−z) − a·w = (ρ−a)·(w−z)
```

If any coordinate is incorrect, fixing the other challenges and varying only that coordinate of ρ necessarily changes the residual. This property is independent of panel count. For nonlinear gates one generally cannot sum witnesses and evaluate just once. Evaluate constraints per panel, then sum that round’s messages. Retain gate evaluations at the point separately per panel.

## Required tables and actual schedules

T counts processed positions and R counts outputs including EOS, with target length T=P+R−1. Low digits need ⌈(28×42T+149×9R)/16384⌉ tables and gates need 3⌈T/27⌉. The 149 in the first formula counts groups of 1,024 among 151,936 vocabulary entries. Each table contains 2²⁴ integers of 3 bits.

|T limit|R limit|Low digits|Gates|Digit capacity MiB|Blocks per digit table|First Fold outputs|Partial evaluation elements|
|---:|---:|---:|---:|---:|---:|---:|---:|
|27|12|3|3|36|16|39,268,352|43,008|
|54|24|6|6|72|8|44,511,232|43,008|
|216|96|24|24|288|8|51,832,832|61,440|
|1,024|128|84|114|1,188|4|72,658,944|87,552|

The [official planner results](../../bench/akita-opening-chain/results/qwen3-fold/panel-plans.csv) give two groups per row for weights and digits, a 256-byte registered weight commitment and a 256-byte request commitment. Reduce weights only once. At 1,024 positions sending gate endpoints costs 38×9×21×16=114,912 bytes. Reduced down values total 1,344 bytes.

First Fold output in the long plan is about 1.85 times that at 27 positions. Input tables and public intermediate values need not scale by this ratio. The 1,024-position plan has 33 times the digits and causal Attention grows still faster. We measure runtime and peak memory in [actual long inference](I0124-prefill.md).
