---
id: I0199
from: [I0001, I0096, I0100, I0104, I0152, I0154, I0162, I0164, I0178, I0186, I0196, I0198, O0028, O0051, F0264, F0723, F0724, F0725, F0734, F0818, F0836, F0982, F1281, F1285, F1288, F1289, F1291]
keywords: [CUDA, mixed precision, lazy reduction, GKR, sumcheck, radix, limb splitting, coalescing, kernel fusion, replay, occupancy, product tree]
---

# Which side of the fourth challenge should expand the short leaves?

[O0051](../observations/O0051-warp-grid.md) shows the importance of restoration. [The earlier limb experiment](I0100-limbs.md) uses short weights and bounds on whole columns. Here each dot has a known length of at most sixteen and a 16-bit unsigned input. No empirical bound on the model is needed. [FLINT](https://flintlib.org/doc/algorithms/linear-algebra/dot-products.html) and [Dao et al.](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf) discuss delayed reduction. The [GKR hardware study](https://arxiv.org/pdf/2612.11503#page=6) motivates consuming values as they are created. [Sable §§9.4–9.5](https://arxiv.org/pdf/2611.14083#page=33) addresses work between these passes, including the transcript. Keep that cost separate in a fixed-challenge comparison.

## Change the restoration arithmetic

After the first three messages the prover knows r, t, u. The eight equality weights can be formed once per tree. For each of their two prime field coordinates split the unsigned representative as l + 2³²h. For inputs aᵢ let L = Σ lᵢaᵢ and H = Σ hᵢaᵢ. With at most sixteen terms both sums fit below 2⁵². In this field the answer is

    (L + 59 floor(H / 2³²)) + 2³² (H mod 2³²).

Both summands are canonical even at the worst allowed input. This uses two short multiply-accumulates per coordinate per value and one final modular addition. It avoids interpolating the two four-term results in the extension. Use the same improvement on the two-round control. Check the count of products and accesses for all the restored entries, including repeated reads by lanes.

## Keep the dependency on the message explicit

For old fourth coordinate x and the current claim C the fourth message needs the curvature K and the difference B−A. At x=0 accumulate B and return B−C. Otherwise accumulate A and return (C−A)/x. Produce K and the required endpoint as each pair of restored entries becomes available, including x=1. The full claim must be the old Boolean average. This never interpolates the future input before the draw. A valid comparison checks both endpoint choices and every final table entry.

Either retain the restored N/8 extension elements, then fold once, or replay N unsigned words with all sixteen equality weights after the fourth draw. Both need 2N source bytes on that final pass. Only the former writes the intermediate 2N bytes. The latter repeats arithmetic. A third control scans a saved table separately to produce the message. Account for the previous N/4 table when using a two-round grid, for partial reductions, and for four ordered challenges. Test both separated and fused production. Neither a kernel time nor its maximum occupancy gives an end-to-end estimate.

[F1292 through F1308](../Akita/ShortRebuild.lean) give the coordinate and round identities. [O0052](../observations/O0052-short-rebuild.md) separates the benefit of the short dot from consuming the fourth message during restoration.
