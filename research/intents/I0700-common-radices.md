---
id: I0700
from: [I0001, I0283, I0548, I0657, I0697, I0698, I0699, F1930, F4936, F4937, F4938, F4939, F4940, F4997, F5005, F5006, O0370, E04959, E04961, E04963, E04964, E04965]
keywords: [mixed radix, shared table functions, compensation bound, digit permutation, octal, modular step, inverse near a third, potential]
---

# How many fixed digit functions suffice for all row plans?

A [short address](I0699-address-window.md) can cost more to decode. [O0370](../observations/O0370-address-window.md) suggests that the last address bit can remove several fixed returns. Is that gap real at all scales? Seek exact bounds within the positional digit and compensation criterion. A lower bound in this family leaves different representative selection, non-positional strides and direct normalization open.

## The test being priced

Let b≤16383, b∣1+av and δ(t) the centered remainder of vt modulo b. Use the [original band](I0697-coupled-direction.md), the [inner order](I0698-inner-order.md), and n=15 or 16 first-word bits. Partition the first word into whole positional blocks. Given its value, r extra digit functions suffice for r+1 blocks. Keep the two low singleton bits of the second word available. Choose any submultiset and ordering of these blocks for the residue, with lengths j summing to m≤14 and 2ᵐ≥b. All unused blocks encode k. The terminal stride s, the two fixed endpoint flags, the other second-word functions and the virtual source low are unchanged. Test

    16385 + Σ (2ʲ−1)|δ(2ⁱ)| + |δ(s)| ≤ b·2^(n+2−m)

where i is the total length of the preceding blocks. This covers a whole direction interval using the displacement spread. It is a sufficient criterion. A row-specific encoding, a nonlinear return, an overlapping stride system or a different approximation guard can escape it.

| First word | Lower bound on extra first-word functions | Common upper bound proved here |
|---|---:|---:|
| 16 bits | 4 | 4 |
| 15 bits | 8 | 12 using all low bits of [I0699](I0699-address-window.md) |

The lower bounds allow a new partition for every row. The upper bound at sixteen bits fixes one partition for every row. The cost excludes the address itself and all other functions. Feasibility at eight in [O0370](../observations/O0370-address-window.md) was a finite observation.

## A displacement potential works in both directions

For the upper bound, take radix 2r. A nearest displacement at the next stride is at most the distance to the candidate obtained by rounding the current multiple and moving a further r periods towards the error. Thus, for uᵢ=|δ(2ⁱ)|,

    2r |δ(t)| + |δ(2r t)| ≤ r b.

Take m minimal with 2≤m and b≤2ᵐ. Use m mod 3 singleton bits followed by ⌊m/3⌋ octal digits. The fixed first word consists of four triples and one implicit nibble. All unused digits are free for compensation. At m≤13 the sum of digit maxima is at most 29. The terminal adds at most b/2 and the available compensation count is at least 32. At m>2 the area exceeds 131072 by minimality, sufficient to pay both 15b and 16385. For m=2 check the original capacity directly.

At m=14, two bits and four triples are active. Sum the radix-two and radix-eight inequalities to get

    u₀+u₁ ≤ 5b/6−u₂/3
    7(u₂+u₅+u₈+u₁₁) ≤ 7(16b+u₂−u₁₄)/9.

Even with u₂ and the terminal bounded only by b/2 the combined cost is at most 14b. Here b≥8193, so the remaining 2b covers 16385. See [F5027–F5032](../Akita/RadixUpper.lean).

## A genuine row attains the obstruction

Choose the 1024-dimensional row

    h = (8191,127,15,4,2,1,0,…)
    X = 760000000 h + (371142,0,0,0,0,448,0,…).

Then S=8192²−8 and (N,D)=16380(a,b) with b=8194, a=760000000 b+3. Every coordinate rounds strictly. Any pair (p,q) with 1≤q≤16383 passing 16383|qN−pD|<D satisfies 16383|qa−pb|<8194, hence qa=pb. Because a and b are coprime and 2b>16383, the only such pair is (a,b). See [F5023–F5026](../Akita/RadixWitness.lean). This is an arithmetic input, with no claim about a trained model.

Here v=2731 satisfies 3v=b−1. Since 3 does not divide 2ⁱ, we have 3uᵢ≥b−2ⁱ. Multiplying by the digit maximum (2ʲ−1) makes all the losses telescope to 2ᵐ−1 in any order. [F5011–F5014](../Akita/RadixPrice.lean) give a general separation lemma and the certificate for arbitrary ordered digits. In this example m must equal 14. At least one first-word block is unused, since the word is wider than the entire residue.

With three returns at n=16, at most five digits can be used, at most three of which can be longer than one bit. The integer tangent 2ʲ−1≥8j−17 is tight at j=3 and 4. Using the actual singleton value gives a total of at least 47 digit units. Therefore the cost before the terminal is at least (47b−16383)/3, already greater than 16b−16385.

At n=15, seven returns allow at most nine digits. The tangent 2ʲ−1≥2j−1 gives 19 units. Including the actual terminal cost 2729 leaves a gap of eleven in the tripled inequality. The exact one-bit slack in 3uᵢ≥b−2ⁱ is at least four at i=1 and at least sixteen at every larger odd position. Put P(i)=−8(i mod 2)−12[i≥2]. The per-block lower bound gains 8(2−j)+P(i+j)−P(i). Summed at nine digits this adds twenty. Fewer digits cost even more. [F5015–F5019](../Akita/RadixBarrier.lean) and [F5020–F5022](../Akita/RadixLayout.lean) cover arbitrary permutations and all representatives of the negative inverse.

The count concerns fixed functions under the stated criterion. Arithmetic validity of the whole grouped decoder, their evaluation in a proof and their cost after authentication are separate steps.
