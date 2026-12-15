---
id: O0059
from: [I0204, O0058, F1354, F1360, F1362, F1364]
keywords: [representative cover, Q10, exact rounding, residual reduction, attention, joint opening, fixed registration]
---

# A cheap cover can still lose on raw bytes

The [same 1,001 decisions](../../bench/akita-opening-chain/results/scoresall/compare.csv) with the same 693 representatives on the Qwen3 0.6B Q10 replay admit a [311,560-byte proof](../../bench/akita-opening-chain/results/folded-cover/one/compare.csv) without the two dense matrices. That saves 6,281,028 bytes against the earlier cover. It still costs 8,211 bytes above using all rows against the entire vocabulary. The extra 151,936 model bytes for norm buckets persist. Including a 4,108-byte request and the entire registration yields 901,293 bytes for the new cover and 741,146 bytes for the ordinary full panel.

The [independent trace audit](../../bench/akita-opening-chain/results/folded-cover/one/audit.log) checked all 152,087,936 scores. Its 132 distinct input IDs give 40,656 live scores across 308 short tiles in addition to the 105,291,648 full scores. The [negative cases](../../bench/akita-opening-chain/results/folded-cover/one/fresh.csv) recomputed the commitments and messages. The two wrong Gram entries failed at the Gram reduction. The two changed raw winners, three wrong gaps and changed last label failed at the model identity. The honest repeat reproduced all eight proof files.

The trial used the given owner map, the Q10 integer bounds and a registered vocabulary with certified column norms. Other prompts can require more than 712 representatives or more than one tile. A covered proof does not establish the cost of finding such an assignment. A drop in the number of computed scores does not imply a proportional drop in total time.
