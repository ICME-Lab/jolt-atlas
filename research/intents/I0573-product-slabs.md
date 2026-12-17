---
id: I0573
from: [I0200, I0216, I0565, I0566, I0567, I0570, I0571, I0572, O0055, O0267, O0269, E04024, E04025]
keywords: [product tree, sumcheck, slab size, binary carry, duplex permutation, GPU synchronization, two poles]
---

# Can we remove most of the serial application draws without changing the words?

The original reduction breaks a long list into complete blocks of 2²¹ words with one tail padded separately. The order of those words, the tile alignment and all zero padding matter. Only the reduction changes. Two neighboring complete slabs of the same width concatenate into a slab with one more address bit. Their products at either pole multiply. Iterate while the larger width fits a fixed public cap. Use each new slab's actual base address in the two score reductions. Do not derive the index by shifting the original address through a fixed width.

For b≥14 the initial draw is followed by b descents. They have 1,2,…,b−1,b−1 weighted rounds, each followed by a challenge. End each descent with two children and another challenge. The first round per descent sends just curvature and the others send two elements. This gives b(b+3)/2 draws and b(b+2) field elements per slab. A merge saves (b²+b−4)/2 draws and b²−3 elements. Each merged proof binds a different point, so its application domain must identify the layout. No work site may be removed from the underlying Akita schedule.

The [CUDA descent](../../bench/akita-opening-chain/research/cuda-readout/gpu.rs) stops below 8192 entries. Depth d before the last starts at 2^(d+1) entries. The last starts at 2^b again. There are (b−12)(b−9)/2 device rounds per slab, each reading two elements before resuming. The higher cap also increases allocation and equality weights. Test the reduction on the same data, distinguishing a CUDA schedule count from observed GPU time. Check [public-row reuse](I0571-known-rows.md) separately and in combination.

## Relation to earlier results

[Paired trees](I0156-paired-trees.md) joined equal widths. [PackedForest](../Akita/PackedForest.lean) F0918–F0923 already covers unequal widths. [ExactStrips](../Akita/ExactStrips.lean) F2988 and F2990 supply the aligned high coefficient and the largest allowed next width. Here the input length to that choice is the old padded count. F3847 constructs the layout for every complete slab and F3848 calls the existing product and terminal theorems on that layout. Apply it separately at each pole. The terminal uses coordinates of the new proof. Calls inside a slab share one point, with each high address selecting its weight. A sequence of distinct slabs still uses separate points and fresh mixing coefficients. Neither a common evaluation of all slabs nor reuse of independently drawn old values follows.

The two roots are the two copy slots of [I0218](I0218-two-point-request.md). With common shifts, F1472–F1475 in [TwoPoints](../Akita/TwoPoints.lean) give the last correction t(1−t)(z₁−z₀)² to the claim and both saved siblings. The weights inside each sibling sum to one. [MultipleRoots.length](../Akita/MultipleRoots.lean) at k=1 charges b²+1 elements through depth b−1. After dropping the copy bit, that depth occurs once more at cost 2b−1. [F3849–F3851](../Akita/ProductSlabs.lean) specialize F2990, F1242 and F0989 to the low tiles, draws, payload and device schedule. These are conditional identities. The compiler, challenge generation, checks on words and registration remain separate obligations.

The [shared upper tree](I0186-cut-forest.md) can retain a smaller local workspace. F1138 permits additional units in the product, whereas the existing histogram already counts its original zero words. Each such word contributes z. Replacing one type of padding by the other would change the roots. [ConstantSuffix](I0451-constant-suffix.md) handles the old homogeneous words by a different computation. [SharedSuffix](I0196-shared-suffix.md) also works with unequal depths, but needs a synchronization point and fresh checks. The [earlier timings](../observations/O0053-shared-levels.md) and [wire overlap](../observations/O0064-suffix-overlap.md) motivate counting the actual transfers and measuring the whole product.

[O0273](../observations/O0273-product-slabs.md) compares all 64 layouts and the separate score substitution. A reduction in the number of draws alone does not predict a saving in the whole proof.

[The rotated H100 cases](../observations/O0275-slab-device.md) confirm the projected readback counts and reduced product times at the larger direct cap. Allow for the extra tracked memory and unresolved warm ordering.
