---
id: I0336
from: [I0001, I0272, I0286, I0323, I0328, I0335, F1812, F2298, F2356, F2357, E02573, E02575, E02579]
keywords: [packed lanes, low bits, zero indicator, column reduction, rank, membership, virtual terminal]
---

# How many columns remain at the packed low terminal?

In [the split](I0335-split-gaps.md), a code represents a tuple of a residues in [0,V). Use a fixed public bijection from the Cartesian power to Vᵃ consecutive values and a translation into the signed source. Include the whole translated alphabet in the table. Use zero coefficients for padding cells. Each emitted low word must pass membership. For example at V=4 and a=8 a signed 16-bit source covers every word, but the untrusted field input still needs that test.

For a packed word kᵢ with fixed decoding rⱼ(kᵢ), the scalar to verify after mixing all required low reads is

    S = Σᵢ Σⱼ (Aᵢⱼ rⱼ(kᵢ) + Bᵢⱼ [rⱼ(kᵢ)=0]).

The coefficients follow from the high endpoint. Prove all other parts of that endpoint, including the sources of any nonpublic coefficients. The high lookup can be analyzed conditionally on correct low answers because the underlying early codes and the decoding functions were fixed. Extend the decoding arbitrarily on invalid inputs. An invalid code activates the missing-key branch of the low proof, even if its contribution to S happens to vanish.

## Exact dimensions

[F2359–F2363](../Akita/PackedLows.lean) give the alphabet, general column form, two simplifications and an obstruction.

- Arbitrary weights take 2a columns. With V≥3 the functions are independent even modulo constants. Varying one lane between 0,1,2 proves this without inspecting a particular layout. This limits a fixed linear basis for all coefficient choices. It does not limit arbitrary nonlinear protocols or additional direct reads of the same source.
- If Aᵢⱼ=uᵢαⱼ and Bᵢⱼ=vᵢβⱼ, use two table functions, the sum of weighted digits and the sum of weighted indicators. More generally sum over a factorization of the coefficients. Include the row factor, mask and padding when checking rank.
- At V=2, one minus the residue is the indicator. Subtract the constant first. There is one general digit column per lane.

## Late argument

With d columns use the [existing diagonal polynomial](I0272-column-lookup.md). Bind all coefficients of degree at most 2d−1 with coefficient d prescribed by S. Then draw the column challenge, bind the projected histogram with Akita or send it in full, and draw two new independent poles. [F2364](../Akita/PackedLows.lean) gives the fixed-prefix bound for a wrong terminal or invalid word. It is at most

    max(d,2d−1)/q + (P+Vᵃ−1)²/q²

for P packed positions below the characteristic and q the field size. Add the high-table and all other reduction errors, including any extra mixing of distinct low claims. The small table can use one element per code. At 128 bits per element this still costs 1 MiB with all 65,536 codes if sent in full. The column polynomial alone has at most 32 coefficients with eight unrestricted lanes. Balance this disclosure against another late commitment, a shorter packing or a cheaper layout.
