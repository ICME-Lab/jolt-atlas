---
id: I0767
from: [I0436, I0611, I0673, I0737, I0756, I0758, I0759, I0762, F0058, F4133, F4135, F4617, F5523, F5665, O0411, E05423, E05424]
keywords: [odd total, mass crossing, interval certificate, predecessor increment, centered value, sparse support, dictionary expansion, long context]
---

# Can one odd row total replace both normalization slacks?

Keep the integer attention rule of [I0611](I0611-row-return.md). For a fixed shift and one visible row let e and f denote the current and preceding masses, including the sentinel. They are integers with 0≤e≤f. The desired crossing is

    Σe ≤ M < Σf.

Keep e in the value calculation. Give the prover freedom to choose a second label w from the closed integer interval [2e,2f] at each genuine gap. Check

    Σw = 2M+1.

Both implications follow by integrality and filling the available intervals. In the inverse direction the field equation must first lift to this integer equation. The output remains M times the diagonal plus Σe(V−Vdiag) before the original scaling and rounding. This differs from using an adjusted weight in the inference rule of [I0737](I0737-pivot-mass.md).

## A short witness

Start with w=2e. Saturate jumps in any order until the next jump would put the current undoubled total above M. At that gap use the remaining odd amount. Only endpoints and odd interior choices need to occur in the dictionary. Ordering belongs to witness generation, with no need to reveal or certify a pivot address. All but one nonzero record cost at least two units. There is always a witness with at most M+1 active records per row, independent of the context length.

Use positive e first. If f≤1 wherever e=0, the smallest honest support is

    |{e>0}| + max(0, M+1 − Σ_{e>0} f).

All positive e require an entry. Each further entry can add at most two. The zero-boundary records are only needed if the predecessor sum on positive e is insufficient. Flat rows of arbitrary length greater than M with e=0 and f=1 attain M+1.

The [formal results](../Akita/OddTotal.lean) prove soundness (F5700), ordered completion and exact equivalence (F5701–F5703), the support bound and its minimum (F5704–F5706), and integer recovery under the stated width condition (F5707). F5701 uses the capped allocation from [I0673](I0673-capped-mass.md) with a strict ranking. It applies to any finite set, without requiring a contiguous numbering in the proof.

## Price the extra choices

For one jump d=f−e, the full interval uses 1+2d choices and the reduced interval uses 1+d+[d>0]. For a monotone table ending at zero with sentinel M+1 the total increase is 2(M+1) in the first case and M+1 plus the number of positive jumps in the second case. Measure actual padding and the cost of count binding on the expanded table. The dictionary can span a power of two even for a small relative increase.

Use t=w−2e as the second label if that makes the cuts cheaper. The equation then reads Σt+2Σe=2M+1. Substitute the same fixed t and adjust the e coefficient in [I0762](I0762-paired-scatter.md). Authenticate every selected pair (e,t), orientation, genuine gap and both address reads. Bind the full advice before compressing tuples. The original dictionary only indexed gaps, so a weighted lookup with a single key per gap cannot simply change its returned value. Future cells must still have zero aggregate labels in the unused orientation.

A dishonest witness need not have the greedy order or a unique odd entry. Any dictionary-admissible choice with the lifted odd sum is sufficient. A support cap used by a protocol needs a check on the actual encoded size and a completeness argument, even if the mathematical relation admits larger witnesses. This saves two slack tests and can reduce sparse records. It does not bound the work of the dense product or establish a faster prover.

## Length-independent capacity

Let x=w/2 for an even, nonzero record produced by the ordered fill. At each positive x at most two labels occur. Either e=x, or the gap is the unique strict drop below x with predecessor x. In the latter case monotonicity determines e. Remove the single odd entry, leaving a total half-price of at most M.

A run costs at least x. A selected binary digit b of a multiplicity costs x·2^b and has a distinct triple of x, b and drop flag. At any price c, charge c per triple and refund max(0,c−x·2^b) on all possible identifiers. For M=4096 take c=64 for runs, restricting b to zero. The refund is 4032. For chunks take c=46, giving refund 3902 across the six relevant exponents. This bounds the even part by 127 runs or 173 chunks. Include the singleton once.

[F5708–F5715](../Akita/OddCapacity.lean) prove the endpoint distinction, the general deficit bound, both numerical caps and the dictionary growth identity. The assumptions at the price step are an injective set of triples and the half-mass bound. The [extremal rows](../observations/O0413-odd-capacity.md) use actual dictionary entries. The run and chunk capacities apply to the indicated honest order, independently of how the labels are physically sorted afterward.

## Incremental cost

Process complete original classes in order. Every class except the pivot class is deleted or maps to one label. The pivot class can split into the full copies, one odd entry and the remaining copies, hence at most two extra runs. For a positive current class the original multiplicity is at most 4096. A split a+b+1 has at most one carry leaving each binary place and no carry above bit twelve. When the current is zero only a≤4096 full copies and the pivot are kept. [F5757–F5762](../Akita/SplitDigits.lean) bound the increase by twelve binary chunks under these hypotheses, including arbitrary original width at the zero boundary. Merging equal labels can only help. Splitting several classes at once would require another argument.
