---
id: I0374
from: [I0001, I0262, I0263, I0264, I0266, I0270, I0323, I0367, I0369, I0371, I0372, F2546, F2547, F2548, F2549, F2550, F2556, F2560, F2562, F2563, F2566, E02684, E02704, E02705, E02706, E02707]
keywords: [vector partitions, joint multiplicities, affine images, quantization, public spectrum, interleaving, Elias gamma code, Akita]
---

# Can several dictionary rows share one signed Akita coordinate?

Partition the distinct public rows into groups of r. Suppose each group has a short code c, with its r rows given by known affine maps f₁(c),…,fᵣ(c). Several signed coordinates can be used when the dictionary is nonlinear. Sort the groups by the vector v of their r occurrence counts. Only the permuted codes enter the private source. Send the number of groups of each type v. For each arm i repeat its row vᵢ+1 times in the [single support product](I0372-support-product.md). Every arm is a real dictionary position. If the total slot count is exactly M, an accepting formal identity consumes every public row exactly once. In particular no test of the short code as a range index is needed for membership, even if an untrusted code could decode outside the intended chart.

The stable statement is membership of every original typed query. A dishonest grouping might rearrange valid rows between charts or code groups. Do not draw an inference about the canonical histogram of the honest implementation from acceptance alone. If selection between layouts is adaptive, fix the layout and spectrum before all product challenges. Include every affine offset, tag and slope in the physical read.

For an example with r=2, let c be a signed 16-bit word and take c+32768 and c+98304. These span all 17-bit keys with one word per pair. For a quantized exponential, one output may occur with all sixteen values of a short residue, or at eight steps of an input bin. The variables can be the shared output and, if needed, a base position. The [aligned runs](I0371-aligned-runs.md) can still be used. Split each vector class size into distinct powers of two. Align the physical chunks and all corresponding expanded arms in decreasing order of the number of codes per chunk. Combine their high interval weights by the public affine maps at a shared low point.

## The cost of a public joint order

For total query mass N, positive v has weight h=Σᵢ vᵢ. Ignoring the slot cap, the generating function for spectra is

    ∏_{h≥1} (1−x^h)^(−binom(h+r−1,r−1)).

There are binom(h+r−1,r−1) nonnegative vectors of weight h, each with an independent multiplicity. See [Granovsky and Stark](https://arxiv.org/abs/1102.5608) for the weighted-partition setting. We need a constructive bound and a layout decoder.

Index v by interleaving its binary digits, starting at the low end. The rank is zero precisely for the zero vector. With positive weight h and b bits in the largest entry, the rank is below 2^(br)≤(2h)^r. Send the positive ranks in increasing order, coding the gap and its class length with the [two gamma codes](I0369-spectrum-size.md). If N is known, decode until the exact mass is reached. The size of the all-zero group comes from the slot count. Multiple charts with only an overall mass need additional framing such as the positive class count per chart. The zero-query case needs no positive entries.

Choose positive B with B^(r+1)≥N. At any bit level ℓ≥q(r+1), count either gaps reaching 2^ℓ or lengths reaching 2^ℓ. For gaps use f=floor(rank/2^ℓ) among selected entries. For lengths use f=rank. In both cases the selected f are distinct positive integers and satisfy

    f 2^ℓ ≤ (2 cost)^r,     cost = h · class length.

Costs at least B·2^q occur at most B^r/2^q times. The remaining ranks must satisfy f·2^q≤(2B)^r. Thus r+1 levels at a time can be charged to one halving of (2B)^r+B^r. Two gamma codes cost at most 8(r+1)((2B)^r+B^r) bits in total. This bounds the number of binary chunks as well. The verifier also pays for all r arms and the real interval and slope masks.

## A matching obstruction

For any k≥1 make the vectors in {1,…,k}^r independently present or absent as single groups. The mass is at most r k^(r+1). Take N>r k^(r+1)+k, and add one group whose first frequency is the remaining mass and whose other frequencies vanish. Fill all remaining groups with zeros. Provided at least k^r+1 groups are available, this gives 2^(k^r) different valid spectra at the same N and slot count. Distinguishing all of them requires at least k^r bits in the worst case. At fixed r the exponent r/(r+1) is therefore tight for disclosing the complete spectrum with enough groups. This argument concerns labels with unconstrained occurrences. It does not lower-bound all lookup proofs or the distributions of an actual model.

See the conditional upper bounds [F2576–F2580](../Akita/VectorSpectrum.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/vector-spectrum/axioms.log).
