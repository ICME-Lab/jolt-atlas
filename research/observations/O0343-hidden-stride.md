---
id: O0343
from: [I0636, O0342, F4330, F4331, F4332, F4333, F4334, F4335, F4336, F4337, F4338, F4339, F4340, E04550, E04551, E04552, E04554]
keywords: [direction stride, conservative slack, bit plane, regular point, exception count, affine envelope, proof bytes]
---

# Can one public byte cover a direction row?

The [scan](../../bench/akita-opening-chain/research/qwen3-packet/stride.py) uses the 18 Q10 histories from run 69, where the selected point, energy, mixed moment and changed channels can still be read directly. It checks the original layout against the [direction accounting](../../bench/akita-opening-chain/results/qwen3-packet/direction-slack.csv). Apply the possible savings to [family n](O0342-merged-words.md), which hides the moments and retains the same points. The projections below hold those points fixed.

## A finite choice of bounds

Keep labels 0 through 63 for the existing explicit representation. Reserve the other 192 for 16 bands, two parities and six consecutive parts. For each parity divide the eligible indices at floor(j·count/6) for j from zero through six. The exclusion of the first stride in the band makes the predecessor distance exactly q=2ᵏ−1. A jump or a band outside 1 through 16 also uses the explicit form.

On [each interval](../../bench/akita-opening-chain/results/qwen3-packet/stride-bands.csv) with endpoint scales D and U choose r by rounding qE/(DU) to nearest with ties up. Set the intercept of the line P to the larger endpoint requirement after adding back r times the stride. For G use the nearest integer v to q(E−1)/((D−q)(U−q)) and take the largest integral intercept admitted by the tangent condition in [HiddenStride](../Akita/HiddenStride.lean). The constant bounds use the larger first quotient and smaller predecessor quotient. All four schemes passed integer comparisons at all 576917 eligible strides, including both limits of every interval. An explicit fallback remains available whenever a conservative slack would be negative. The label alone does not prove membership. Two committed words and a projected sum constrain the index and complement.

## Replay on the 24 prompt tokens and 1001 requested predictions

Of 58368 rows, 38 require explicit handling before the slack test. The [frequency tables](../../bench/akita-opening-chain/results/qwen3-packet/stride-frequency.csv) show the remainder by band. The last column includes 27648 bytes saved by sending exactly k−16 high planes for the 36 wide rows. The existing directory and explicit fields cost 212025 bytes before both changes.

| Bounds | Parts | Further fallbacks | Hidden | Direction bytes with planes |
|---|---:|---:|---:|---:|
| Constant | 1 | 3483 | 54847 | 74683 |
| Affine | 1 | 1465 | 56865 | 70647 |
| Constant | 6 | 1403 | 56927 | 70523 |
| Affine | 6 | 74 | 58256 | 67865 |

With six affine pieces 63 rows lose on the passing test and 11 on the predecessor. Of the 58256 hidden indices, 58238 are nonzero. A scalar product over 64·1024 cells costs 16·(1+2·16+2)=560 bytes per lane for the claim, round messages and both endpoints. Holding all other lengths constant would move the 980455-byte single lane to 836855 bytes. For the constant history, width packing alone saves 460800 bytes. In the one-position case hiding the stride alone loses 672 bytes across the two lanes, while packing saves 19200. See [all cases](../../bench/akita-opening-chain/results/qwen3-packet/stride-cases.csv). The net_B field excludes packing and packed_B excludes the extra scalar proof.

No challenge-dependent opening change, GPU time, reader time or soundness loss has been measured here. The projected product has to use the actual direction in both energy and state equations. The endpoint must be opened with the same trace, including both spare words. The reader can regenerate the envelope from the label independently of the witness.
