---
id: O0238
from: [I0001, I0406, I0432, I0435, I0513, I0517, I0519, F3485, F3486, F3487, F3488, F3489, O0213, O0231, O0232, E03050, E03655, E03663, E03714]
keywords: [Qwen3-0.6B, GSM8K, rank switch, nonadjacent form, RMSNorm, shared root, paired generations, address bound, quality tolerance]
---

# The rank switch kept 661 eligible answers on the reused 1063 problems

Keep the [complete r20 arithmetic](O0213-quality-confirm.md) except for the [hidden and final normalization](../intents/I0519-shared-slopes.md). In 64 fixed histories with 22956 positions, the shared integer root and the independent C++ calculation agreed on all 1339895808 signed outputs. Each of 57 stages per request was checked at every input position. The prediction digests and the mean loss agreed on all 17375 targets. The [earlier full-history comparison](O0231-scale-history.md) measures the change from the original r20.

Use the same 1063 non-thinking GSM8K prompts, rank set 256 through 1318, integer cap of 512 generated tokens, temperature 0.7, top 20 then mass 0.8 and shared seed 2979 as O0213. Use its original BF16 and r20 streams. Recompute the rank switch autoregressively. A strict success requires a stop and the right number in the last simple box. Require every shifted address in each integer history to fit 17 bits. Include all questions.

| Rule | Stops | Correct | Eligible | Last numeric correct | Peak address |
|---|---:|---:|---:|---:|---:|
| BF16 | 1033 | 653 | 653 | 659 | — |
| Original r20 | 1034 | 660 | 660 | 668 | 116861 |
| Rank switch | 1035 | 661 | 661 | 664 | 124989 |

The [independent audit](../../bench/akita-opening-chain/results/shared-slopes/audit.log) checked every cached token digest and grade. The largest observed normalization energy was 70860337267483 and the largest divisor was 263058. This does not establish the bounds on new inputs.

## Paired eligible differences

Differences and limits use percentage points. Resample whole paired problems via the exact integer bootstrap coefficients. Retain the conservative one-sided tail allocation 1/6000 and 49/6000 of [O0213](O0213-quality-confirm.md) for comparison.

| Rank switch versus | Wins | Losses | Change | Paired 95% | Lower sensitivity |
|---|---:|---:|---:|---|---:|
| BF16 | 88 | 80 | +0.753 | [−1.599,+3.104] | −2.8735 |
| Original r20 | 71 | 70 | +0.094 | [−2.070,+2.258] | −3.4672 |

Under the lower sensitivity, rank switch clears illustrative three- and five-point margins against BF16 and only five against r20. Neither one-point comparison clears it. The interval in both cases includes zero. Reusing the panel during exploration precludes treating this as a fresh confirmatory selection. This does not set the acceptable loss, test other tasks or establish relative speed. Compare [proof times](O0232-centered-normalization.md) only at identical histories and scopes.

See the [procedure](../../bench/akita-opening-chain/research/shared-slopes/README.md), [fixed controls](../../bench/akita-opening-chain/results/shared-slopes/fixed.csv), [batch peaks](../../bench/akita-opening-chain/results/shared-slopes/batches.csv), [paired grades](../../bench/akita-opening-chain/results/shared-slopes/items.csv), [counts](../../bench/akita-opening-chain/results/shared-slopes/summary.csv) and [all contrasts](../../bench/akita-opening-chain/results/shared-slopes/quality.csv).
