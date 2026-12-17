---
id: I0621
from: [I0001, I0591, I0615, I0618, F3951, F3952, F3953, F4202, F4205, F4206, O0294, O0321, O0324, E04411, E04437]
keywords: [vocabulary projection, two tails, signed histogram, score distribution, variable precision, greedy, top twenty, Qwen3.5-0.8B, Qwen3-4B-Instruct-2507]
---

# Can the existing exact scores select a short certificate for the entire vocabulary?

After the [exact leader selection](I0591-readout-grid.md), take T one raw unit below the last leader's rounding bin and Sᵢ the exact integer score of row i. Only an auxiliary projection depends on the choice of j in [1,256]. The step is s=8192j. Keep the same selected model, policy, every required position and supplied answer. Keep all checks on C, e, the projection, support and exact outsiders.

## Cost of moving one index

With gap G=T−Sᵢ and row radius Rᵢ, approximate the true displacement by floor(G/s)−e₀Rᵢ. For a fixed nonnegative forecast e₀, the last j with a high positive edit is P=floor(G/(8192(65536+e₀Rᵢ))). The last j with a nonnegative displacement is H=floor(G/(8192e₀Rᵢ)). A zero second denominator has a constant sign set by G. The change in predicted cost from j to j+1 equals

    13·count(H=j) − 5·count(P=j).

Each old high edit costs five bytes and a negative nonleader carries eight further bytes. There are k known leaders. The signed histogram can minimize the forecast at every admissible step without any other vocabulary product. Try e₀ equal to the ceiling of sqrt(width/12), a heuristic using mean squared residual of 1/12 per channel. No distribution assumption enters verification. Compare a conservative alternative with last indices for widths 65536 and 2ERᵢ using the registered upper limit E on e. It can overprice edits but should bound the two tails simultaneously.

## Decision

Check the [old step choices](../observations/O0294-readout-grid.md) and all sparse lengths against real 0.6B requests. Include one and twenty ordered leaders, ties, the long repeated and altered requests and short shapes. Preserve prefill. Compare the estimates with the actual projection using exact integer arithmetic, without allowing the realized auxiliary error or the second product to affect the selected step. For [the other tied models](../observations/O0324-lower-ceiling.md) retain the same twelve synthetic directions. Price new edges, signed digit range, capacity and GPU latency independently. A rare increase beyond a reserved edge limit can outweigh the average improvement.

[Exact replay](../observations/O0328-gap-tails.md) reproduces the old lists. The byte-priced scan shortens each of the fifteen distinct real histories in aggregate. The Q11 top-twenty panel benefits more at 4B than 0.8B. Proceed to a matched device comparison on the 0.6B requests and revisit the ceiling on the other models.
