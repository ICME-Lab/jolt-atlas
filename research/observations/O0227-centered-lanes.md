---
id: O0227
from: [I0075, I0161, I0168, I0190, I0472, I0504, I0505, I0507, I0515, I0516, F0047, F3405, F3409, F3410, F3470, F3471, F3472, F3473, F3474, F3475, O0031, O0216, O0226, E03631, E03632, E03633, E03634, E03635, E03636]
keywords: [Qwen3-0.6B, half sign, full state, time lane, signed subset, projection tail, initial run, channel occupancy]
---

# Centering on time lanes kept the recomposed entries inside the response bound

Recompute the two complete Q10 matrices X,Y from the [ten histories](O0216-block-filter.md). Apply a [centered filter](../intents/I0516-centered-lanes.md) with 128 response slots and 128 lanes. Use the same signed subsets for both answers. Check the two weighted reductions independently. Require answer magnitudes at most 67108863. After placing zeros at the [initial run](O0226-prefix-energy.md), all ten histories passed in each row below.

| Source | Axis | Peak ordinary | Peak centered | Largest log₂ tail bound, ordinary | Largest log₂ tail bound, centered |
|---|---|---:|---:|---:|---:|
| X | Channel | 56123855 | 47996562 | 0.00 | −7.12 |
| X | Time | 13721723 | 11037542 | −112.25 | −475.88 |
| XY | Channel | 61408570 | 47206096 | 0.00 | −6.65 |
| XY | Time | 18639714 | 12443620 | −79.25 | −347.29 |

Without masking the initial run only two of ten centered trials pass for each source in time order. The union bounds in the table are binary64 estimates from the exact lane energies under ideal independent symbols. They address honest responses at fixed inputs. They are separate from soundness, empirical failure frequencies and any fallback.

At p1001 the centered X-only time option at m=64 gives a peak of 14239013, 32768 response bytes, 560978816 subset additions and log₂ upper estimate −245.60. With m=128 and both planes there are 65536 response bytes and at most 16 parity bytes. The X-only orientation can derive parity from the existing row energies. XY occupancy after masking is 5226 channels, 290409 nonzero entries and 5351424 aligned cells. A channel vector pays for every time position in its slot.

See [reproduction](../../bench/akita-opening-chain/research/centered-lanes/README.md), [all projections](../../bench/akita-opening-chain/results/centered-lanes/projections.csv), [occupancy by stage](../../bench/akita-opening-chain/results/centered-lanes/slots.csv) and [totals](../../bench/akita-opening-chain/results/centered-lanes/support.csv). The initial run still requires separate authentication. No short-product premise, Akita packet, prover time or advantage of a time-first join follows from this replay.
