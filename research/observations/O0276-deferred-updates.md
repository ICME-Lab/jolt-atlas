---
id: O0276
from: [I0523, I0529, I0533, I0543, I0559, I0570, I0575, F3020, F3522, F3563, F3855, F3857, F3858, F3859, O0248, O0258, O0271, E04044, E04050, E04051]
keywords: [Qwen3-0.6B, once24, deferred updates, transposed weight, residual bound, signed correction, joint model, raw gate, activation disclosure]
---

# One weight exceeds signed twelve bits in the 224 output tiles

The [reconstruction](../../bench/akita-opening-chain/research/deferred-updates/README.md) used the [once24](../intents/I0543-short-prefix.md) BF16 checkpoint, folded gains and digit rules. The 149 vocabulary blocks include zero padding after row 151935. Place eight 1024² blocks for each of 28 layers after them, ordered as transposed O, Down base and Down refinement, split into two, three and three pieces respectively. The [224 tiles](../../bench/akita-opening-chain/results/deferred-updates/tiles.csv) comprise 234881024 words before any encoding change.

| Output | Stored integer interval | Outside signed 12 | Largest sufficient input width in bits |
|:---|:---|---:|---:|
| O | −2432 to 1536 | 1 | 33 |
| Down base | −328 to 362 | 0 | 47 |
| Down refinement | −4 to 3 | 0 | 44 |

The −2432 at layer 5, O piece 0, inner index 700, channel 13 is at block 189 with zero-based numbering. Registering −384 there requires subtracting 2048 times the corresponding point mass at every logical use. This includes partial projections. Another choice adds 448 throughout O and removes the constant contribution. Either change needs a fixed public rule. These numbers describe the unchanged logical integers. The [earlier matrices](../../bench/akita-opening-chain/results/deferred-updates/inner.csv) require their own treatment. Raw folded Gate and base Up have 349 and 66 signed-12 exceptions. The folded V matrix was measured after shift restoration.

The [per-channel caps](../../bench/akita-opening-chain/results/deferred-updates/prefix.csv) used H radii with bounds 32786 and 8209, exact nonnegative mass 4096 and the actual repetition of value heads. For each raw gate cap g use (g+512) div 1024 and (g+4096) div 8192 for the two absolute label bounds. Multiply the Up bounds by these limits before contracting absolute Down digits. The two Down terms are added at matching channels. All [old FFN](../../bench/akita-opening-chain/results/level-ffn/layers.csv) and [attention](../../bench/akita-opening-chain/results/folded-prefix/heads.csv) maxima agree. Including the actual per-channel embedding envelope times 2²⁴, the largest cumulative coordinate bound is 296545435456275600, below 2⁵⁹. The looser sum of per-layer maxima and the old embedding limit is 300305610814952319. These bounds apply to every chronological prefix under the stated hypotheses. The result concerns a coordinate. A score or an inner product needs its own argument.

On all [64 previous sources](../../bench/akita-opening-chain/results/deferred-updates/histories.csv), X−D recovered the scaled registered embedding exactly for each of 22956 live positions. The 17375 targets and their supplied prefixes are unchanged. Removing D shortens the public input from 376387600 to 188332048 bytes over these requests. Disclosing the full 229376 signed i64 inputs to the output products instead would add 42124443648 bytes, including 1148715008 bytes on the 512-target case. That is a representation count. No new proof or replay of the individual update products was performed here. The reduction still needs to establish the source equations and every earlier normalization and attention read.
