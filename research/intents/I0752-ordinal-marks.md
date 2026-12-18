---
id: I0752
from: [I0098, I0181, I0270, I0322, I0363, I0438, I0736, I0741, F5538, F5539, F5540, F5541, F5542, O0396, E05336]
keywords: [ordinal, sparse lookup, virtual mark, zero tail, causal rectangle, address, query block, multiplicity, GKR]
---

# Can a record number authenticate a whole query block?

I0741 takes h from the dense position. That position is a witness. In contrast the order of the sparse records is public even when their destinations are private. Within one slab take a set S of dense sites and a list J of records. Fix position pⱼ, reported key bⱼ, true key gᵢ and a multiset D of keys with both adjacent labels zero before the pole challenges. Use any fixed injection h from J into nonzero marks. Require exact equality of

    {(gᵢ, Σ_{j:pⱼ=i} h(j)) | i ∈ S}
    {(bⱼ, h(j)) | j ∈ J} ⊎ {(d,0) | d ∈ D}.

The right side has |J| nonzero marks. Each nonzero dense mark needs at least one distinct in-domain destination. Equality forces all destinations into S and makes them distinct even if two marks would cancel. Only list entries need distinct nonzero codes. The dense terminal is the sum of h(j) q(pⱼ) with q extended by zero to invalid addresses. This extension is essential. An aliased out-of-domain coordinate must not contribute. The argument works with a nonzero list even when the unused dense positions outnumber the entire mark alphabet.

## Four queries per key

Use complete rectangular blocks with four consecutive queries as the fastest axis. Record j contributes one destination and four reported keys. Its marks are 4j+l+1 for l=0,1,2,3. Extend the scalar to the mixed field injectively and additively. If p is a valid block, a factored terminal with low coordinates r,s reads just

    eq(high,p) (4j+1+r+2s).

At a weighted terminal the same block reads the folded row intercept and slope and one projected value. Any totally silent block can be absent. A retained block may include silent sites. Exclude zero marks and ordinal wraps, including in the last slab. Do not silently aggregate products across slabs with the same local codes.

Split at the first differing time bit above the bottom two bits. For a fixed prefix, the later half of the interval supplies queries and the earlier half supplies keys. These are full rectangles. The final four-position diagonal triangles are small enough to handle densely. This separates both addresses and removes comparison masks from the sparse retrieval. A containing head and interval must agree between the two addresses. Account for that test, active proof lengths, all committed lists, the tail histogram, the reductions of the true scores and actual gathering of equality, row and value coefficients. A smaller set of active blocks alone gives no timing prediction.
