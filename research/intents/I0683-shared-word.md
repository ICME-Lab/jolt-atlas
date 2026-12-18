---
id: I0683
from: [I0001, I0330, I0661, I0662, I0666, I0667, I0669, I0671, I0673, I0681, I0682, F4527, F4530, F4559, F4564, F4583, F4617, F4716, F4722, F4734, F4737, O0360, O0364, E04806, E04808, E04811, E04813, E04817, E04818, E04819, E04820, E04821, E04822, E04823, E04824, E04825, E04826, E04827]
keywords: [common low remainder, phase sharing, integer contrast, uniform precision, fixed-point grid, affine correction, corner wraps, denominator, balanced obstruction]
---

# Can finer quantization always buy one shared low word?

[The finite precision experiment](../observations/O0364-dyadic-family.md) leaves open whether increasing the denominator can restore exact agreement under a constraint on the low remainders. Separate four different conditions.

1. The differences of symbols from one feature agree modulo g across columns.
2. Every numerator including its bias has the same remainder modulo g at each input.
3. A freely chosen integer phase per input works for all the output columns with fixed coarse scores.
4. One shared quotient suffices for the actual reads after a small extra comparison.

The phase can depend nonlinearly on the row in the third case. Matching the low remainders of affine numerators imposes additional consistency across rows. Is that extra requirement ever necessary for the proof? Seek both an exact all-precision test and small examples that distinguish the four conditions. Account separately for the cost of computing and proving a correction.

## A small separation

[The seven-unit example](../Akita/SevenWords.lean) is a proof for all positive integer precisions. Let the inputs be (7−k,k), k=0 through 7. The desired outputs are f=⌊2k/7⌋ and h=⌊23k/28⌋. Both are signed integer reads with just one final rounding. At the corner scores 2k and 5k a common phase of three for k=4,5 and zero elsewhere gives both quotients after division by seven.

Now permit arbitrary affine terms (A+ak)/(7g) and (B+bk)/(7g), with floors taken after summing. Seven endpoint inequalities force

    7g/4 < a < 7g/3,     21g/4 < b < 35g/6.

Matching differences means g divides b−a. Thus b−a is either 3g or 4g. In the former case the same inequalities give g<B−A<2g. In the latter they give g<A−B<2g. A common low word would force both the intercept and slope differences to be multiples of g just by testing k=0 and 1. This is impossible at every precision.

If only matching differences is required, the minimum g is five and the smallest power of two is sixteen. At g=16 the numerators 21+29k and 93k work. Put q=⌊29k/16⌋ and r=29k mod 16. The first quotient uses q+1 plus a carry when r≥11. That carry matters only if q+1 has remainder six modulo seven. On this domain the only affected q is twelve. By F4744 the complete answer is

    f = ⌊(q+1)/7⌋ + [q=12],     h = ⌊(q+4k)/7⌋.

The low remainder need not be consumed by either output. The proof still has to account for q, the two final divisions and the indicator. A different consumer of r would change the result.

## The exact role of input caps

Take integer inputs with 0≤xᵢ≤uᵢ, every uᵢ positive, and 0<M=Σxᵢ<Σuᵢ. Fix one index o. By [F4745–F4749](../Akita/CappedCongruence.lean), g divides x·w+b everywhere on this slice iff

    g divides Mwₒ+b,     g divides wᵢ−wₒ for all i.

Reserve one unit of space at i and one at o. [F4617](../Akita/CappedMass.lean) can still allocate M−1 units. Adding the last unit at either position gives the required exchange. One admitted row then tests the remaining constant. Conversely the conditions give wᵢ=wₒ+gBᵢ and Mwₒ+b=gt, so x·w+b=g(x·B+t) even for signed mass-M inputs.

Apply this result to the difference of two biased numerators. Every table sharing one remainder with a reference read n(x) has the form n(x)+g(x·B+t) on the entire mass hyperplane. The common quotient ⌊n(x)/g⌋ suffices for all final reads. In particular, a positive cap which removes the vertices does not weaken this modular identity at an interior mass. At either extreme mass the slice contains just one vector. Coordinates of cap zero can be removed first.

## What the grid can and cannot fix

For a specified integer part bₓⱼ=x·Bⱼ+tⱼ consider the labels

    yₓⱼ = floor((x·w+g bₓⱼ)/(gM)).

The row x is repeated across the columns j. [F4750–F4753](../Akita/IntegerCells.lean) transfer the [balanced-cell criterion](I0682-balanced-cells.md) directly to these signed integer reads. Two weighted collections with equal aggregate x and incompatible lower and upper totals exclude every denominator. If no such obstruction exists, a shared w exists for every sufficiently large g. The coarse terms themselves still have to be chosen.

For a reference numerator including an arbitrary common intercept s, absorb s/M into every reference coefficient before applying the rational criterion. This uses the mass equality. A solution on some grid suffices when the question quantifies over precision. It need not preserve the original g. At a prescribed g the residual bias can improve feasibility and must be retained, as in [O0364](../observations/O0364-dyadic-family.md). The [all-precision calculation](../observations/O0365-phase-resolution.md) performs the outer choice of integer terms as well.
