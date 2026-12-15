---
id: I0233
from: [I0001, I0135, I0225, I0230, I0231, O0083, O0084, F0575, F0576, F0582, F1564, F1568, E01952]
keywords: [Akita, W13, model registration, negacyclic convolution, Chinese remainder theorem, H100, sparse Fold, batched opening, independent verification]
---

# What changes when the full shared model point has to verify against a registered root?

[The dense benchmark](../observations/O0084-dense-rounds.md) left the 373 terminal values unauthenticated. Register exactly the same signed synthetic source at full size, preserving the zero padding. Connect the 24 local checks to those values through one opening of the ordinary Akita commitment. Let Akita produce and check the entire transcript including setup checks, rejections and recursive reduction. The diagnostic row point and local inputs can remain public. Price the reusable registration, setup, online proof and a separate verifier with no source. Test altered inputs at each boundary.

## Registration hypothesis

The [earlier digit path](I0135-inner.md) used two primes for negacyclic inner commitments. Keep p = 1073692673 and q = 1073668097 with the [same 2048th roots and centered reconstruction](../Akita/Inner.lean). A model row now contains 2²⁵ signed products per output. Using 32-bit limbs would lose the interval guarantee. For each canonical setup entry x below 2⁶⁴, set

    l = ((x + 2²¹) mod 2²²) − 2²¹
    h = floor((x + 2²¹)/2²²)
    m = h mod 2²¹
    t = floor(h/2²¹).

Use a widened addition or add bit 21 of x after shifting right by 22. Then x = l + 2²²m + 2⁴³t. Each limb has magnitude at most 2²¹. Thus even the negative endpoint of a 13-bit digit permits recovery of each signed sum via the centered lift if the modular transforms are correct. Check this condition and the fused arithmetic separately. Reuse one input transform per modulus for three limbs of each of two rows. Compare the resulting two-row inner images against direct arithmetic and the upstream verifier.

[Harvey](https://arxiv.org/abs/1205.2926) describes lazy reduction. [Earlier work on GPU NTTs](https://doi.org/10.1109/ACCESS.2025.3570024) and the [previous implementation](../../bench/akita-opening-chain/research/qwen-fold/inner.metal) motivate keeping the forward stages in local storage. The product, layout, memory and cost of the standard downstream proof still need controls. No result on a synthetic source establishes a matched proof of the integer model.
