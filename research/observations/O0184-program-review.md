---
id: O0184
from: [I0464, O0072, O0075, O0111, O0132, O0168, O0173, O0175, E03300]
keywords: [Akita, Qwen3, Qwen3.5, Qwen4, Maverick, cost decomposition, fixed sequence, occurrence tree, Gated DeltaNet]
---

# The largest potential saving depends on both the statement and the architecture

The [audit](../../bench/akita-opening-chain/research/program-review/README.md) recomputes [stage shares](../../bench/akita-opening-chain/results/program-review/scope.csv) from existing producer clocks. There is no new sampling of time. For a named interval A in total T, report A/T, the hypothetical saving A/(2T) at half cost and T/(T−A) if removed. Both scenarios assume every other duration stays fixed and the entire decrease reaches the critical path. A parent can include a child and a load can hide computation. Never sum these rows. Changes to scheduling or arithmetic need fresh measurements.

| Statement | Clock | Interval | Seconds | Total s | Share | Half cost saves |
|---|---|---|---:|---:|---:|---:|
| [Q10, 1001 predictions](O0072-direct-bins.md) | one direct-120 online run | QA ranges | 18.937 | 83.393 | 22.71% | 11.35% |
| same | same | QA fractions | 12.676 | 83.393 | 15.20% | 7.60% |
| [Maverick, 24 last predictions](O0111-causal-maverick.md) | one H100 online run | final model opening | 36.867 | 649.008 | 5.68% | 2.84% |
| same | same | exposed opening wait | 88.703 | 649.008 | 13.67% | 6.83% |
| same | same | attention | 94.320 | 649.008 | 14.53% | 7.27% |
| same | same | attention occurrences within that interval | 27.815 | 649.008 | 4.29% | 2.14% |
| [v16 virtual FFN](O0175-constant-suffix.md) | mean of 64 warm requests | tree | 1.331 | 3.137 | 42.41% | 21.20% |
| same | same | public table | 0.018 | 3.137 | 0.57% | 0.28% |
| [g26 attention at 345](O0168-strip-proof.md) | median of 3 warm exact trials | tree | 0.932 | 1.544 | 60.39% | 30.19% |
| g26 attention at 609 | median of 4 warm slack trials | tree | 2.884 | 4.085 | 70.60% | 35.30% |

Maverick used 24 slots of length 1024 with one final choice each. Q10 includes prefill and a long response. The FFN has public layer inputs and outputs at 22,956 live positions on 64 supplied pairs. Attention has public arrays and disclosed advice on WikiText prefixes. The latter two use separate arithmetic and inputs. Their tree timers include work outside the duplicate pole levels. Timing a reduction on either cannot identify an end-to-end speedup. In particular a two-pole saving needs two poles in the baseline.

## Structural counts

For one unpadded sequence, [these counts](../../bench/akita-opening-chain/results/program-review/sites.csv) use the [text configurations](O0132-qwen-targets.md) and the [small FFN](O0173-swiglu-proof.md) and [attention](O0168-strip-proof.md) dimensions. Each active FFN channel counts once. A score is one query-head pair of causal positions, including the diagonal. For Qwen4 bound the selected keys at prefix length i by 4 min(512,⌊i/4⌋) + (i mod 4), before any duplicate or other masks. No indexer, router, residual mixing, embedding or output head is priced here.

| Model at 1024 | Active FFN | Selected scores at most | Raw recurrent state over time | Two 128-wide reads |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 88,080,384 | 235,110,400 | 0 | 0 |
| Qwen3.5-9B | 402,653,184 | 67,174,400 | 12,884,901,888 | 201,326,592 |
| Qwen4-35B-A3B | 188,743,680 | 83,968,000 | 16,106,127,360 | 251,658,240 |

For Qwen3, 16(T+1)/2 = 3072 at T=383. On the 9B model the corresponding equality is 8·16(T+1)/2 = 32·12288 at T=6143. On the 35B model the group budget first excludes a complete group at 2052. At 4096 its selected score bound is 1,007,288,320 against 754,974,720 active FFN channels. A full matrix after each step is a counterfactual. The two vectors count the pre-update key prediction and post-update query in [I0417](../intents/I0417-delta-innovation.md). The 64-fold difference in scalar sites excludes their verification, integer certificates and transient author state. No time ratio, lower bound or model-quality result follows.
