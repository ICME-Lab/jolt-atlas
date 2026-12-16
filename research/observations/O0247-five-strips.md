---
id: O0247
from: [I0001, I0147, I0268, I0270, I0480, I0493, I0496, I0497, I0512, I0514, I0527, I0537, I0538, F3612, F3613, F3614, F3615, F3616, F3617, O0208, O0209, O0225, O0246, E03769, E03770, E03771, E03773, E03774, E03775, E03776, E03777, E03778, E03779, E03780]
keywords: [Qwen3-0.6B, Gated DeltaNet, integer division, asymmetric pair, ordered remainders, Rice coding, scaled dictionary, power of two cancellation]
---

# Sparse high shifts depended strongly on which end of a division was exposed

Use [five types](../intents/I0538-five-strips.md) with B=65536 and a single early word. Reconstruct each pair and round-trip a public directory giving the nondefault positions and their two-bit labels. The free escape uses the same positions with a 9-bit label for the feedback inputs or 10 bits on the earlier square. Both include explicit headers. The [191 small rectangles](../../bench/akita-opening-chain/results/five-strips/small.csv) passed full image checks. The [large counts](../../bench/akita-opening-chain/results/five-strips/grid.csv) use F3617.

## Earlier square

On the ten original [Q10 histories](O0208-short-pair.md), all 610888704 state and Q/K pairs had the same ordered choice problem as before. The first type missed 4729877 sites. In order left, right, bottom, top, the other four were used 1185075, 1184363, 1180056 and 1180383 times. The larger [2048-type tree](O0209-pair-types.md) shares a type over many positions. Its previously calculated bit format was smaller in aggregate.

| Input | Five types, bytes | Free escape, bytes | Earlier tree estimate, bytes |
|---|---:|---:|---:|
| Ten histories | 6239016 | 10968893 | 5201892 |
| State on pmax | 305557 | 537233 | 255881 |
| Q/K on pmax | 450443 | 792101 | 375229 |

## Asymmetric rectangle

Reconstruct the exact [synthetic trajectories](O0246-feedback-cover.md), checking all U,Y digests. There are 33554432 pairs per clock across 64 trajectories. The first image missed 4239697 pairs overall against 1247233.23 expected for independent uniform remainders at the same gate indices. In the slow weak r16 case at gain 16 it missed 256000 of 524288. Uniformity would be misleading here.

The alternative with two early coordinates uses 512 first slots and 128 second slots. Put A=2g−1, C=floor(AB/511), T=AB−511C. Use R=x+Cj+T b, S=z+B t. Without the bit, the first interval stops at D−T. Supply b=1 only there and zero elsewhere. Either bit is safe by F3605. The reverse experiment counts sites R<T that would need the opposite exception. At fixed C,T one can instead use b=[j=511] and pay to obtain that function. The final gap C+T fits B for every tested gate, and all pairs reconstructed with this deterministic alternative as well.

| Clock | Five-type misses | Five-type bytes | Top flags | Top bytes | Reverse flags |
|---|---:|---:|---:|---:|---:|
| Slow | 1936493 | 1140279 | 0 | 320 | 748069 |
| Mid | 433703 | 486955 | 1979 | 3487 | 109039 |
| Unit | 1236392 | 915631 | 4144 | 6214 | 232614 |
| Jump | 633109 | 628482 | 0 | 320 | 471805 |
| Total | 4239697 | 3171347 | 6123 | 10341 | 1561527 |

There is a structural reason for the two zeros. Each retained write carries at least 2ᵏ where k=9−(current exponent−oldest retained exponent), including the current time. The drive has a factor 512 and both biases and both divisors also contain this factor. Both remainders were divisible by 2ᵏ throughout. In the slow and jump settings k=9 for every position. T<512 leaves no top flags. At mid and unit, k=9 held on only 20 and one of 4096 rows per trajectory respectively. Upward ties have R=0 and can concentrate at the opposite end.

See [Q10 data](../../bench/akita-opening-chain/results/five-strips/classic.csv), [feedback data](../../bench/akita-opening-chain/results/five-strips/feedback.csv) and [reproduction](../../bench/akita-opening-chain/research/five-strips/README.md). These are additional public bytes for the choice only. The two-coordinate option must carry both a nine-bit and a seven-bit coordinate and certify their joint membership. Charge every source, dictionary, mask projection, variable stride, lookup and proof. These figures measure neither wall time nor quality of a trained recurrent head.
