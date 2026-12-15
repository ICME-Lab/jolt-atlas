---
id: O0072
from: [I0218, I0220, F1497, F1508, O0071]
keywords: [Akita, signed Q10, direct bins, public reciprocal, full request, public replay, paired lookup]
---

# Direct public reciprocal columns saved 8,780 packet bytes at target 120

On the same 1,001 predictions as [O0071](O0071-two-point-request.md), the [five completed comparisons](../../bench/akita-opening-chain/results/direct-bins/difference.csv) at local targets 120, 124, 126, 127 and 128 removed 8,832 application bytes and 274 challenge calls each. The [target-120 trace](../../bench/akita-opening-chain/results/direct-bins/work.csv) went from 4,898 to 4,624 calls. Its opening grew by 52 bytes to 76,197. The whole packet fell from 314,161 to 305,381 bytes. Net savings ranged from 8,623 to 9,114 across the five packets.

The [plain reader](../../bench/akita-opening-chain/results/direct-bins/verified.csv) accepted all 1,001 outputs in each 13-file public replay with 18 group checks per packet. It rejected [29 changes](../../bench/akita-opening-chain/results/direct-bins/checks.csv) at target 120, including a wrong count limb and a different reduction profile. The saved trials do not establish a verifier speedup. The regenerated count control, gap variant and timed reader rotation remain open.

The [streamed producer](../../bench/akita-opening-chain/research/paired-memory/README.md) passed the dense arithmetic comparisons. Its full request bytes and peak footprint still need measurement.
