---
id: O0377
from: [I0634, I0723, O0354, E05194, E05195]
keywords: [Qwen3-4B-Instruct-2507, readout, tied vocabulary, exact shortlist, ceiling, greedy, top twenty, displacement]
---

# A single marked interval screens all 1,243,444,224 tested logits

Use all eight [head histories](O0354-head.md), their 1,023 targets each and the same 151,936-row BF16 embedding rounded to Q12. The Q10 gain has maximum magnitude 9984. The ceiling of the embedding norm ranges from 1473 to 6575. The [replay](../../bench/akita-opening-chain/research/qwen3-4b/screen.py) checks every original direction hash, every embedding part and the eight previous greedy winner hashes. Binary64 matrix products have an integer bound on the sum of absolute products by Cauchy–Schwarz. The script checks scattered integer products as well. Reproduce with the same cache as [qwen4b](../../bench/akita-opening-chain/research/qwen4b/README.md) via `python3 screen.py WORK`.

For each row take the smallest j≥1 satisfying both 8192j·2²⁰>b₁−min S and 8192j·(32767−26)≥‖Y‖, with b₁ the greedy cutoff in [I0723](../intents/I0723-uniform-poles.md). Use that query for both policies. The step index ranged from 10 to 42, query length rounded up was at most 2424, and e at most 16. The error test used the cap 26. Counts include every entry at or above the rounded threshold, even if it loses a tie.

| Policy | D minimum | D maximum | Exact products | Beyond leaders | Largest row | Largest window |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | −89,864 | 999,190 | 21,681 | 13,497 | 47 | 3,444 |
| Top twenty | −689,727 | 929,663 | 571,614 | 407,934 | 387 | 77,607 |

The [result rows](../../bench/akita-opening-chain/results/qwen3-4b/screen.csv) include the hash of each concatenated list of ascending int32 IDs followed by their int64 scores per target. No word required more than one displacement. The upper and lower limits are empirical. A different sequence could require another step, extra exact work or explicit rejection. All scores were computed for honest selection. These counts apply to proof obligations and establish no timing, wire-size, generation-quality or standalone soundness claim.
