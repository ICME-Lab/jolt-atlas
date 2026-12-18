---
id: I0686
from: [I0432, I0448, I0608, I0644, I0657, I0666, I0668, I0673, I0684, I0685, F4088, F4764, F4772, F4776, F4778, F4781, E04849, E04854, E04855]
keywords: [heterogeneous precision, product quantization, channel scale, RMS normalization, rational squared radius, padding, relative error]
---

# Can channel precision be allocated with one quadratic budget?

[The uniform result](I0685-ratio-distortion.md) compares to the nearest integer vector. Suppose channel i must instead lie in mᵢℤ with mᵢ a positive integer. Keep the original Euclidean direction. Write y=m⊙h, A=P/Q>0 for the target energy and a=√(‖X‖²/A). Use

    q Q 2⟨X,y⟩ = p(P+Q‖y‖²),    hᵢ=RN(qXᵢ/(p mᵢ)),    p,q>0.

Can the same guarantee against the best code on this grid follow from just b²Σmᵢ²≤A? This would include the unit grid for every width at A=n b². The original score stays separable. A heterogeneous choice of steps can be attractive for small code alphabets or a later projection, but multiplication by mᵢ must be charged somewhere.

## Reduction

[The grid cover](../Akita/RatioGrid.lean) uses a common multiple C of the steps. Put D=P Q b² and R=P b. On a virtual domain of size P² place D mᵢ² copies of C Xᵢ/mᵢ for each i. Fill the remaining slots with zero. The precision inequality is exactly the condition for the required number of spare slots to be nonnegative.

[The transport identities](../Akita/RatioTransport.lean) show that the virtual input norm squared is D C²‖X‖² and the radius squared is D A. The input divisor becomes C a. Each copy rounds with numerator C p and denominator q to hᵢ, including the signed ties. Every virtual denominator is D times the physical denominator for an output of this form, and the numerator is multiplied by D C. Every squared error is multiplied by D. Conversely all returned copies coincide by canonical rounding, with zero in the padding.

[The main results](../Akita/RatioPrecision.lean) are

- F4791 gives a unique h for every nonzero X, every positive grid and positive rational A. This part needs no step budget. Use R=P and D=P Q without padding.
- F4792 gives (4b²−2b+1)‖X/a−m⊙h‖² ≤ (4b²+2b+1)‖X/a−m⊙z‖² for every integer z when b≥1 and b²Σmᵢ²≤A. This includes every width on the uniform grid. The four-coordinate equality from F4781 is a special case.

All multiplicities, C and padding are eliminated in the statement. They do not enter an implementation or the data to be authenticated.

## Costs

At A=n·256², doubling the step on one quarter of the channels permits b=193. The change in the comparison factor is modest, but the sum of squared steps rises to 1.75n. This affects the underlying absolute error. A bound relative to a coarser reference alone cannot justify changing the inference rule. The output y need not fit into the alphabet of h. If a subsequent weight row w uses folded coefficients mᵢwᵢ, examine their signed accumulators, their representation in an opening and the input caps together. No measured throughput or model quality follows from the reduction.
