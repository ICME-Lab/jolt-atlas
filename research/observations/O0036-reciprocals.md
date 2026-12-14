---
id: O0036
from: [I0170, F0935, F0936, F0937, F0938, F0939, F0940, F0942, F0944, F0946, F0947, F0948, O0033, O0034]
keywords: [residual energy, RMSNorm, reciprocal, integer division, hidden state, high word, weighted residue, Qwen3-0.6B]
---

# Full residual certificates fit in the existing norm and high groups

In [the eight Q10 runs](../../bench/akita-opening-chain/results/reciprocals/compare.csv) both early groups had spare capacity for [I0170](../intents/I0170-reciprocals.md). The verifier read no public residual energy or scale vector. The [independent accounting](../../bench/akita-opening-chain/results/reciprocals/sizes.csv) recomputed the integer roots from the prior [packed](O0034-packed-forest.md) data and checked both encodings of every scale. It found that replacing the exact radicand by the Q/K expression after floor division by eight would change 10 scale values on wiki00 and two on p1001. For example, at step 1 and time 403 on p1001 the exact root and reciprocal are 11,433 and 93,916. Early division gives 11,432 and 93,924.

[The timing breakdown](../../bench/akita-opening-chain/results/reciprocals/phases.csv) counts one additional internal claim and six extra time projections. On p1001 the high reduction now uses 100,352 projected pairs. No additional scalar or Akita evaluation is sent. Both product file lengths stay unchanged. Replacing 57·8T bytes removes 466,944 bytes for 1,024 rows, independent of the number of predictions. The remaining variation on p1001 costs 27 bytes, leaving 1,173,286 packet bytes or 1,100,874 with reversible transport. The request and fixed material take 4,108 and 443,016 bytes. Of these packet bytes 154,896 are 9,681 weighted residues and 8,192 are the quotient support. The cover still carries 4,194,304 bytes for its head alone.

The single M3 Pro run with four workers took 61.98 s and 0.43 s for p1001 with 5,875,794,752 and 623,545,152 peak bytes. The earlier run took 61.90 s and 0.43 s. Removing the verifier's 58,368 pairs of integer square roots and divisions does not by itself imply faster verification.

[Two new arithmetic transcripts](../../bench/akita-opening-chain/results/reciprocals/relations.log) rejected a changed radix digit and an exchange of complete certificates that preserved the lookup multiplicities. [The four retained checks](../../bench/akita-opening-chain/results/reciprocals/checked/compare.csv) matched all public files of the original runs. After reserving the 171 scale slots, the smallest remaining high capacity was 882 in p54 and 2,692 in wiki00 among the long inputs. The checked inputs do not establish completeness for arbitrary prompts.

[The rotating comparison](../../bench/akita-opening-chain/results/reciprocals/matched.csv) used one executable, four workers and three orders for two inputs. All 18 runs reproduced all 16 public files of their own format. The medians on p1001 changed from 62.38 to 62.44 s for the prover and stayed at 0.44 s for verification. The prover peak median fell from 5,906,482,048 to 5,835,227,904 bytes. The verifier peak median rose from 612,420,416 to 622,578,432 bytes. On wiki00 the prover medians were 57.00 and 56.93 s, with verifier medians of 0.38 s. Individual peak changes went in both directions. These local measurements support a reduction in bytes without establishing a speed or memory advantage.

[Independent replay](../../bench/akita-opening-chain/results/reciprocals/replay.log) reproduced ten previous tables with 1,276 rejections. The new [mutation table](../../bench/akita-opening-chain/results/reciprocals/rejections.csv) contains four accepted controls and 248 rejected changes.
