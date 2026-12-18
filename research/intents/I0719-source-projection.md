---
id: I0719
from: [I0001, I0684, I0698, I0704, I0712, I0713, I0715, F3039, F4755, F4760, F4985, F5117, F5125, F5275, F5302, F5341, F5357, O0374, E05100, E05103, E05106, E05158, E05159, E05160]
keywords: [normalization, source projection, local capacity, completion, score envelope, mixed width, block decoder]
---

# Which partial inputs can actually occur at a fixed normalization divisor?

The [coupled decoder](I0713-local-addresses.md) charges 44 bits per site and the [projected alternative](I0717-local-extraction.md) pays a global read to avoid a third range position. For a fixed local decoder, how much room is forced by valid rows alone?

Use the two comparisons for the ceiling of the optimal ratio with nearest rounding at d. A partial input has a simple necessary test. The sum of the maxima over its individual coordinates cannot exceed dR². Can the unused score be filled by a single coordinate, even if the earlier comparison must keep the entire current direction? Look at the jumps between consecutive integer arguments of the scalar maximum.

The decoder model must specify the auxiliary information available. Count effective full address tuples with fixed divisor and fixed public data. A hidden input-dependent choice of decoder, a pooled aggregate or a globally checked linear read changes this counting problem. Compare individual sites and small blocks and investigate when transposing the bits of local addresses attains the lower bound. Check separately what the box implies for affine reads.

## Exact projection

For R ≥ 2 and integer d > 1 define f(x) = max over integral h of h(2x−dh). A nearest h attains the maximum. The projection onto any proper set S of coordinates is exactly

```text
Σᵢ∈S f(xᵢ) ≤ dR².
```

Each missing coordinate has nonnegative f so this is necessary. For the reverse direction use the remaining budget A. We have f(0)=0, f(dR)=dR². The right optimizer at x+1 is at most R for x+1≤dR. Its score at x gives f(x+1)≤f(x)+2R. Choose the largest x in the integer interval [0,dR] with f(x)≤A and fill all other missing inputs with zero. The deficit is strictly below 2R≤R². Decreasing d by one adds R²+Σ h² to the score on the same h. Thus every comparison passes even with full retention. See [F5435–F5440](../Akita/ScoreFill.lean) and [F5441–F5445](../Akita/SourceSection.lean). No fixed parity or extra coordinates for a sum of squares are needed.

[The actual 1024-channel statement](../Akita/SourceVolume.lean) includes the source cap when 8192d ≤ 2^62 and every fixed set of required retentions. For one input the projection is exactly [−dR,dR]. For many it contains the integer ball of that radius, since d f(x) ≤ x². In particular k sites admit every tuple with |xᵢ|≤m if km² ≤ (Rd)².

## Consequences for fixed decoders

For an arbitrary function from full local addresses to source tuples that covers every valid row, there must be at least (2m+1)^k addresses. [F5451–F5452](../Akita/SourceBits.lean) give two thresholds at R=8192.

- One site requires at least 44 bits when d ≥ 2^29. The count is 16384d+1, including both endpoints.
- Four sites require at least eleven 16-bit words when d ≥ 2^27. Set m = 4096d. This includes the complete intervals of both 44-bit layouts.

No condition is imposed on the decoder away from the used addresses. Count every bit from which the local tuple is recovered, including virtual digits. The argument neither lower-bounds explicit witness size nor rules out the use of other row information or the [global support read](I0718-walsh-choice.md). The [four-site question](I0720-four-word-layout.md) asks for a matching packing and its fixed functions.
