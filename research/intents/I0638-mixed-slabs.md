---
id: I0638
from: [I0001, I0169, I0175, I0437, I0573, I0574, I0588, I0589, I0592, I0593, I0626, I0635, O0055, O0273, O0275, O0345, F0918, F0919, F0920, F0922, F0929, F3847, F3848, F3928, F4296, F4314, F4321, E04569, E04570, E04571]
keywords: [mixed occurrence, product tree, GKR, fractional lookup, dummy padding, high address, terminal sharing, CUDA Graphs]
---

# What can larger product trees buy after reducing the working memory?

The 1024-source [stride proof](../observations/O0345-hidden-stride.md) has a 205724-byte prefix and 631152-byte suffix. The GKR message budget now outweighs the whole prefix. The [slab comparison](I0573-product-slabs.md) found a speed gain under an older host schedule. The device now handles the entire transcript. Its [checkpoint](I0593-pair-curve.md) also changes the memory cost of joining descents.

## Preserve the previous multiset

Use one or two large range trees instead of eight. At n=1024 the old circuit counted 960 planes of n·1024 words. The allocated tail through 1024 planes is already zero. Treat the added 64 planes as fixed unmarked zeros on both sides at the two nonzero poles. Keep the histograms, count proof, marks including vocabulary padding and dummy multiplicities unchanged. Prove cancellation with the new polynomial and the same signed trace terminal. No artificial factor may remove a false comparison.

## Concatenate the occurrence types

Place the 84 Gate calls of size 1024n first, then 448 reflected triangles of size n²/2, then 448 half diagonals of size n/2. Use n equal to a power of two from 16 through 1024. Split at a public power-of-two capacity, rounding only the last slab up. Prove that each unit stays whole. A vacant site has key and weight zero, requiring the original pole checks. The existing affine mixed-fraction identity still applies on the occupied set. Retain one challenge pair per slab at the terminal after all endpoints have been sent. Slice the actual point by each local shape. Offset the high index by the unit's position in the slab. Check the compressed diagonal evaluation and the constant shift in the gap expression, including empty and padded cells.

## Evaluate a memory frontier

Compare cap exponents (29,27) and (30,28) for range and occurrence against (27,26) with the old separate lists. Check exact wire counts, intermediate allocation bounds and the maximum number of coordinates used by the old device kernels. Keep the old family as a matched control. Measure full GPU time, memory, verifier time, fresh inconsistent controls and the changed conditional losses. The cap and the padding policy are open choices. Retain the existing safety, quality and assurance boundaries.
