---
id: O0283
from: [I0585, I0127, I0128, I0192, I0221, I0559, O0072, O0075, O0205, E04123, E04125, E04126]
keywords: [Qwen3-0.6B, once24, Q10, p1001, Akita, source widths, working set, causal packing, request memory]
---

# What changed on the same 1001 predictions?

Use the [original IDs](../../bench/akita-opening-chain/research/shipping/README.md) with 24 prompt IDs, 1001 supplied greedy targets, 1024 causal rows and 152087936 vocabulary comparisons. [The streamed Q10 run](O0075-paired-memory.md) on an M3 Pro with Metal and four Rayon threads had a median producer time of 86.76 s, including 83.7834 s online, 8030409216 bytes of peak process footprint, a packet of 305381 bytes and a verifier time of 0.43 s. The first once24 integer control agreed with the supplied ID at 976 positions. From the first difference at zero-based offset 39 it continued on the supplied history. Reproduction results differ.

The [old groups](../../bench/akita-opening-chain/results/direct-bins/groups.csv), [widths](../../bench/akita-opening-chain/research/causal/layouts.rs) and [initial control](../../bench/akita-opening-chain/results/shipping/initial-p1001.json) give these [dense layouts](../../bench/akita-opening-chain/results/shipping/layouts.csv) including padding. Count one source cell before commitment decomposition.

| Item | Q10 | once24 |
|---|---:|---:|
| Registered cells | 603979776 | 772800512 |
| Model bytes at declared widths | 905969664 | 1545601024 |
| Request-specific cells | 5421793280 | 510656512 |
| Request bytes at declared widths | 3470000128 | 1021313024 |

Old online groups have 270 × 2²⁴ three-bit slots, 1288 × 2¹⁹ signed words, 12 × 2²⁰ bytes, 10 × 2¹⁶ words and 194 × 2²⁰ words. The new groups use 451 × 2²⁰ early words and 37748736 late words of 16 bits. The digit group dominates the old count. Projecting Gate, Up, Down and rounding residues avoids binding all their per-use digits. Finer grids and two retained weight diagonals increase registration. The old producer exploits sparse storage, sharing and streaming. Neither layout predicts peak memory.

At fixed model dimensions, dense inference and Gate sites scale linearly with source count T. Readout scales with response length times vocabulary. Both have 88080384 Gate sites and 235110400 causal scores, the quadratic term in T. The old [attention count](../../bench/akita-opening-chain/results/rotary-rectangle/prices.csv) alone was 968884224 including packed gaps. The [four residual words](../intents/I0192-stage-product.md) add 239075328. The new layout counted 982515712 range sites including readout. Its joint lookup adds all Gate and causal score sites. These checks have different costs per site.

A square has 469762048 positions. Reflecting the strict prefix of each short row into its complementary long row and handling the missing short diagonals separately recovers the exact causal count. Only 76546126 sites had nonzero current mass. Every gap and predecessor still matters.

The uncompressed row, tail, score and count data already exceed 16 MiB. Expanding every early cell to two extension elements would take 14.09375 GiB. These first control counts precede connected proof timings and memory changes.
