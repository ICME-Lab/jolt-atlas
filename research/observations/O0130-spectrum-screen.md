---
id: O0130
from: [I0254, I0256, I0264, I0293, I0371, I0372, I0373, I0374, I0375, O0111, O0119, E02711, E02713, E02714, E02715]
keywords: [Akita, spectrum, signed coordinates, quantized lookup, partial reads, Q10, affine charts, subring dimension, histogram]
---

# A smaller dictionary witness can increase recursive work

The [screen](../intents/I0375-spectrum-screen.md) uses two retained sets of four real histograms, nine Qwen3-0.6B Q10 inputs, and signed schedule generation. These are operation sizes and partial communication counts. No new model proof was timed.

## Typed products

[The two client-layer pairs](../../bench/akita-opening-chain/results/spectrum-screen/sources.csv) have 247,463,936 and 259,129,344 occurrences. The router adds 11 full planes and one eighth of a plane on the odd layer. The gate and normalization programs use 63 and 64 planes. The 466,908 distinct public typed rows fit alongside the inputs in a depth-28 tree. [The original four comparisons](../../bench/akita-opening-chain/research/binary-trace/binary.py) account for 4 × (12,064 − 16 + 9,184) = 84,928 bytes using the [occurrence lengths](../../bench/akita-opening-chain/research/low-products/low.py) and [gate framing](../../bench/akita-opening-chain/research/clamp-starts/gate.py).

The new [subtotals](../../bench/akita-opening-chain/results/spectrum-screen/joint.csv) add a complete spectrum to a 14,336-byte joint product. Layout selection for the last two policies used only layer 0. All four rows keep both fresh tag vectors. Words are per client, with 393,216 slots available.

| Fixed layout | Signed words | Layer 0 bytes | Layer 1 bytes | Layer 0 intervals | Layer 1 intervals |
|---|---:|---:|---:|---:|---:|
| Single positions | 518,924 | 26,934 | 27,454 | 21,756 | 22,231 |
| Adjacent pairs where possible | 277,565 | 82,541 | 76,677 | 132,702 | 129,244 |
| Minimize spectrum | 393,188 | 27,367 | 29,572 | 23,883 | 26,816 |
| Minimize intervals | 393,193 | 27,412 | 28,551 | 22,444 | 23,596 |

The [interval selection](../../bench/akita-opening-chain/results/spectrum-screen/policy.csv) leaves the dense 65,536-entry norm range unpaired. Its layer-0 metadata would have increased from 16,403 bits to 245,221 bits using adjacent pairs. Several sparsely hit branches instead share one coordinate among eight positions. Every tested physical interval aligned at feature 640 or above with the time axis first in [the integer audit](../../bench/akita-opening-chain/results/spectrum-screen/audit.log). All 16 previous count planes can be removed under the stated reading assumptions. The typed terminal, full verifier and wider live product still need evaluation.

For 24 clients [the planner](../../bench/akita-opening-chain/results/spectrum-screen/catalog.csv) changes from 423 polynomials of 24 variables to 399. Physical input falls from 14,193,524,736 to 13,388,218,368 bytes. The challenge subring dimension goes from 128 to 256, increasing the number of partials from 108,288 to 204,288. The sum of root and recursive output lengths increases from 128,098,816 to 130,196,608. The signed payload estimate goes from 79,692 to 79,691 bytes. This optimizer does not minimize the root witness alone.

## Q10 ordinary residuals

Every one of the [4,032 head summaries](../../bench/akita-opening-chain/results/attention/quotient.csv) matched on pair count, nonzero labels, zero gaps, largest gap, two threshold counts and maximum denominator. All [nine unmarked histograms](../../bench/akita-opening-chain/results/spectrum-screen/qwen.csv) fit one centered 10-bit count per key. The observed maximum is 307. At length 1,024 the full-mass plan occupies 228 planes, the one-word count control and the one-coordinate layout each occupy 226. Adjacent pairs occupy 225.

For seven inputs of length 1,024 the individual-coordinate spectrum alone takes 81,084–81,131 bytes when codes span 10 bits. At 16 bits and unchanged residuals this becomes 3,648–3,661 bytes because there are 16 charts in place of 1,024. Enlarging the entire trace for this saving would change the PCS cost. On p1024 at width 10 the one-plane saving with adjacent pairs raises the spectrum to 312,961 bytes. The 32-digit comparison in the typed case is a poor guide to this trade.

An arbitrary request can exceed the observed count cap. A complete proof would need a fallback, an authenticated exclusion of one marker per row or an explicit extra marker class, and all the remaining checks of the gap procedure. There is no comparison of end-to-end proving times, privacy or soundness of a complete noninteractive system.

[Reproduction and limits](../../bench/akita-opening-chain/research/spectrum-screen/README.md).
