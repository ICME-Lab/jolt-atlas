---
id: I0737
from: [I0736, I0435, I0436, I0611, F2957, F2966, F4132, F4133, F4135, F4136, E05267, E05268, E05269, E05271, E05272, E05274]
keywords: [common mass, flat scores, integer softmax, long context, ordered prefix, predecessor, pivot, weighted lookup]
---

# Does the choice of where to put the last units matter at long lengths?

The current row uses a budget M=4096 and an output factor 64. When a flat row has more than M visible keys, no positive identical integer weight can pass and the diagonal receives the entire mass. This is an arithmetic diagnostic. It is not a claim about the frequency of flat rows in the checkpoint. Compare raising M and changing how the remainder is assigned. Do not change the registered profile for a speed measurement.

## A finer crossing

For a shift c and visible indices j=0,…,n−1 set xⱼ=c−sⱼ, eⱼ=E(xⱼ), fⱼ=E(xⱼ−1). Extend E to negative inputs by M+1. At the first passing shift, Z=Σeⱼ≤M<Σfⱼ. Find the longest prefix p with S(p)=Z+Σ_{j<p}(fⱼ−eⱼ)≤M. Choose r=M−S(p). Use the adjusted gap x′ⱼ=xⱼ−[j<p] and weight E(x′ⱼ)+r[j=p].

The shift and pivot can be checked together. For a pivot in the visible range, S(p)≤M and S(p)+fₚ−eₚ>M imply the original crossing. The partial increment r is bounded by one table step. The two integer slacks are small even when n is large. With equal scores and a unit jump every weight is a floor or ceiling of M/n. A tie order can bias which positions receive the extra units. Measure distributional and downstream error independently. The total mass still limits support.

## What the prover must bind

Bind p and both slacks, or equivalent constrained expressions, before the row challenges. Center the value projection at the pivot. Simultaneously test the adjusted current total and the difference at the single pivot. The existing two-label column can carry the necessary degree-two coefficient. The adjusted gap and weight require a prefix and an equality read at p plus a value read. A secondary table, if used, must connect those reads to the same early p and projected value data. Include the cost of that connection, including its commitment, and the range proof for the pivot. A scalar identity alone is insufficient.

For larger M adjust the integer output factor so the product stays 2^18. Test whether the current absolute product bounds guarantee the unscaled FP64 matrix step. Include the changed mass table, sentinel width, output guard, registration and integer lift as well as the resulting policy and quality changes.
