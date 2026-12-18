---
id: I0768
from: [I0233, I0735, F0991, F1578, F5515, O0388, O0412, E05430]
keywords: [signed commitment, negacyclic transform, Shoup multiplication, lazy residues, bit reversal, register radix, H100]
---

# Can the fresh signed commitments avoid a separate twist?

The inner signed transform is live for the trace and histogram. [O0388](../observations/O0388-signed-stages.md) reduced the number of CRT primes. Retain those primes, roots, decompositions and reconstruction. The staged CUDA forward transform multiplies every source coefficient by ψ^j, evaluates at powers of ψ² and outputs frequencies in bit-reversed order.

## Fold the twist into each stage

Take N=2^d and ψ^N=−1. At depth s, let m=2^s, h=N/m and k be the reversal of the s high output bits. A partial result at offset j is

    Σ_{a<m} X[j+h a] · (ψ^((2k+1)h))^a.

The root state is the unmodified input. At the next step combine offsets j and j+h/2 by multiplying the latter by ψ^((2k+1)h/2) and taking the sum and difference. Squaring this multiplier gives the preceding point. The two signs append a bit by changing the frequency to k or k+m. At depth d the result is the desired evaluation. All multipliers are already present in the twist segment of the existing root table.

## Register and integer constraints

For a 2048-word polynomial use 128 threads, sixteen registers of data each. Partition the binary stages into four, four and three. The first group transforms the high nibble. Transpose to hold a complete middle nibble and then two groups of eight low coordinates per thread. Check the logical permutation, shared-memory addresses and final canonical order against the old transform. No table generation or host arithmetic belongs to a replay.

For B=2³², p<B/4 and a multiplier w in [0,p), keep the existing second word t=⌊wB/p⌋. For 0≤x<B the high word q=⌊xt/B⌋ satisfies 0≤xw−qp<2p. The low word of the difference therefore suffices. Given inputs below 4p, subtract 2p at most once from the first. Use the product below 2p for the second. Both the sum and the difference with a 2p bias then remain below 4p. The matrix kernel expects canonical residues. Remove the biases at the last store.

Measure the register order separately with and without deferred reductions. A saved multiply count alone cannot predict a GPU gain. The serial setup cost of the registered model, repeated inner products, recursive commitments, forward inference and the application reductions are distinct costs.
