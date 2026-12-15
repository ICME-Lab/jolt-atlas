---
id: I0274
from: [I0001, I0144, I0150, I0166, I0172, I0185, I0216, I0264, I0266, I0268, I0272, O0113, F0058, F1720, F1812, E02228, E02229, E02231, E02232]
keywords: [rounded exponential, plateau, affine key, parity, common alphabet, score gap, weighted lookup, Akita, causal attention]
---

# When does a single signed word suffice for a narrow table with a long plateau?

[Q10](I0144-quotient.md) drops twenty score bits and already represents its exponential by an uncommitted function. [The comparison workload](I0264-causal-maverick.md) drops only seven. It currently stores a short exponential and a residual separately. Look for a common principle depending on the actual integer rule. Use the zero plateau even when its empirical frequency is modest. Avoid trusting any range inferred merely from a signed Akita source type.

## An alphabet shared by both reads

Let L be the short bin width and let J be the first index from which the given function e is identically zero. Put T=JL. For positive even W and 0<L≤W assume an independent upper bound D<T+W² on the integer gap. Use a single signed word s=k−W and two affine field keys

    a = Wk
    b = 2(D−T) − k.

Build one dictionary with the following rows. The right column is the value of F on the left key.

| Key | Index range | F |
|---|---|---:|
| 2Wr | 0≤r<W | 0 |
| W(2r+1) | 0≤r<L | 0 |
| 2(Lj−T)−1 | 0≤j<J | e(j) |

Below T take k=2(D mod L)+1. At and above T take k=2((D−T) mod W). This covers every integer from zero to T+W²−1. Integer lifting is needed only for a+Wb=2W(D−T), with bounds on a,b,D. A valid a is even and cannot be a fine bin. If b is nonnegative both k and b are nonnegative, so D is on the plateau. If b is negative, k is odd and D=Lj+r for a narrow remainder. Thus F(a)=0 and F(b)=e(⌊D/L⌋). Neither a flag nor a last shifted start is necessary. The coverage bound alone does not rule out gaps beyond the stated envelope. That is the job of the independent score bounds.

The [formal argument](../Akita/GapAlphabet.lean) proves both directions and the concrete field lift for clipped scores. With W=32768, L=128 and J=2307, s fits signed 16 bits and all keys fit signed 32 bits. A purported s is determined even as an arbitrary field element. The [axiom audit](../../bench/akita-opening-chain/results/gap-alphabet/axioms.log) also covers the following bounds. Constant nonzero plateaus can be subtracted and their known contribution restored for each actual occurrence.

## How close is this to the minimum?

If all 1072398209 gaps from 295296 through 256·2047² are admitted, each needs a different pair of keys for exact decoding. A decoder whose output depends only on the second key reserves at least 966 different second keys for [the distinct positive values](../../bench/akita-opening-chain/research/causal-maverick/attention.py). A common alphabet of size N must have N(N−966)≥1072398209. Thus N≥33235, compared with 35203 here. Both use a padded size of 65536 for a single binary domain. A table allowed to depend on both inputs, a model certificate excluding gaps, or a different representation changes the question.

## Projecting a read

In the [single-column version](I0272-column-lookup.md) assign both keys the same weight 1+r w for a projected coefficient w. The contribution to the desired diagonal is wF(b). Include the sum of the unweighted labels before drawing r. The paired fraction at a pole z has

    denominator = (z−a)(z−b)
    numerator   = (1+r w)(2z−a−b).

The numerator is affine in z. The denominator has the public secant correction of [I0216](I0216-two-points.md). At 40×1024×512 logical pairs, two poles price the ideal comparison at most 2/|F|, conditional on fixed data and the exact checks. The latter F denotes the proof field. It excludes the projection, interactive reductions, opening and noninteractive conversion. A valid projection must use the mirrored strict and inclusive masks and the known selected-maximum contribution. One option first reduces a dot product of e with its value coefficient, then makes w a public equality vector at its terminal. Another option carries the private w into the lookup. Prove its terminal relation in either case.

Applied at this shape, the construction removes 20 signed exponential planes per slot and keeps 20 residual planes. The two key tests remain. It replaces many simple products by fraction operations, adds a late Akita vector and may disrupt sharing with the other scalar range tables. No proof-wide improvement follows from the table or plane count.
