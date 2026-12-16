---
id: I0499
from: [I0001, I0327, I0334, I0426, I0432, I0495, I0498, F2903, F3376, F3377, F3378, F3379, F3380, F3381, O0210, E03049, E03098, E03536, E03538]
keywords: [GSM8K, exact attention, displacement, sparse corrections, enumerative coding, allowed runs, complete token histories]
---

# How often does preserving the same score table need an exception?

On the six group17p10 units an overflow of the direct [17-bit address](I0498-plateau-repair.md) occurred on 316 generated answers. The count of affected questions alone fails to distinguish a single far-tail site from a systematic shift of an entire row. Recompute all affected histories and the separate [frozen panel](../../bench/akita-opening-chain/results/answer-proof/fixed.csv) under teacher forcing. The other 747 original maxima suffice to count exceptions at width 131072. Only the fixed panel supplies a common workload for changing a proof.

For width B and step L≤B−max Tᵢ, each excess g≥B can take j=1+floor((g−B)/L) steps. Then B−L≤g−jL<B and thus every displaced address gives zero. With a single permitted nonzero class, [the bit condition](../Akita/PlateauRepair.lean) also allows moving every gap in [Tᵢ+L,B). Fix a head and a query and consider the allowed runs over its live keys. An interval with a forced site can never cross a forbidden site. Conversely the hull of the forced sites within one run works. Thus one interval per occupied run is optimal within this row. Transpose the condition to group by key across later queries. Compare both with an enumerative code for the exact set of forced sites.

All encodings must be fixed first, checked for bounds and decoded to an unambiguous map. A public representation reveals the selected addresses and can require extra work at a verifier evaluation. A hidden version must pay for the corresponding consistency tests. Compare public list lengths separately from the other costs in [the original verification rule](I0327-direct-gaps.md).

The [matched replay](../observations/O0218-repair-history.md) finds 43 forced positions at width 131072 on the fixed workload. Of the 64 requests, 44 need no position and none needs more than seven. Prefer the simple bounded list at this width when disclosure is allowed. A narrower alphabet needs a separate saving in the lookup itself to justify its added complexity. The condition for one displacement can depend on the history, so retain a wider or multiple-displacement branch for other inputs.
