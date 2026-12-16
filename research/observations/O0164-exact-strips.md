---
id: O0164
from: [I0432, I0433, I0434, I0438, F2983, F2984, F2985, F2986, F2987, F2988, F2989, F2990, O0161, O0163, E03057, E03060, E03061, E03062, E03065]
keywords: [Qwen3-0.6B, exact strip, unpadded forest, rectangular padding, per-request length, communication, paired poles, direct gaps]
---

# Exact occurrence forests can halve the leaf count on the observed generations

Keep each trajectory of [the original pilot](O0161-unit-reasoning.md) and [its short-history comparison](O0163-sink-quality.md). Use the actual prompt plus generated count minus one. Count a direct gap per live key and compare [the proposed strip layout](../intents/I0438-exact-strips.md) to [the 1024-style schedule](../intents/I0434-sink-proof.md) scaled to the enclosing binary height T. The padded control uses 224T²+256T full slots or 96T²+256T min(T,128) mixed slots. Both use a forest capped at 2²¹ leaves. Allowing 1% extra slots per request, choose the smallest paired-tree wire with ties broken by area.

| Model rule | Live billions | Padded billions | Exact / padded | Exact wire / padded wire | With 1% slack, slots / padded | With 1% slack, wire / padded |
|---|---:|---:|---:|---:|---:|---:|
| g26 | 8.196 | 16.430 | 0.499 | 0.584 | 0.500 | 0.518 |
| Group 17 Q10 phase | 7.863 | 15.990 | 0.492 | 0.580 | 0.493 | 0.510 |
| g26 with 32 + 96 | 5.964 | 12.245 | 0.487 | 0.612 | 0.489 | 0.529 |

For full g26 the exact schedule uses 80065664 total strip side positions and 1112904 extra positions for cuts across 5709 trees. Its modeled paired-tree bytes fall from 67382000 to 39349216 and to 34879568 with slack. The [per-request calculations](../../bench/akita-opening-chain/results/exact-strips/requests.csv) cover every observed length. The two BF16 streams and earlier quantizers in the [summary](../../bench/akita-opening-chain/results/exact-strips/summary.csv) are length controls only. The archived Q10 protocol has different leaves.

At [358 positions](../../bench/akita-opening-chain/results/exact-strips/examples.csv) the full count changes from 58851328 to 28788928. At 1024, the full exact schedule would cost 9120 more tree bytes to save only 32768 slots. Allowing a little padding can give a much better communication tradeoff. These are layout counts. Actual wall time depends on irregular indexing, terminal scans, prover arithmetic and any cost outside the forest. There is no change to the model or its answers.
