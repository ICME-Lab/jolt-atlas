---
id: I0466
from: [I0216, I0432, I0443, I0451, I0464, I0465, F3180, F3181, F3184, F3185, F3187, O0173, O0175, O0184, E03303, E03304, E03305]
keywords: [LogUp, pole transfer, virtual SwiGLU, Akita, paired evaluation, low-bit shifts, matched control]
---

# Does an earlier merge save time after sharing the integer operations?

Apply the [quartet reduction](I0465-pole-transfer.md) to the virtual arm of the [FFN experiment](../../specs/akita-virtual-swiglu.md). The keys G are signed base-field values. Each numerator combines an integer Up product with independent feature and row projections and a common shift. Keep this full extension value. Use the [same compact suffix](I0451-constant-suffix.md), with zero dummy weights and keys. Hold the integer policy, table size, pins and both commitments' contents fixed. Change the proof transcript only after drawing the two lookup poles. Test both root values and both terminal components against direct evaluation, replay new messages independently and reject changes including a protocol substitution.

At each pair with additive shifts a,b and weights u,v, store S=a+b, P=ab, U=u+v, C=ub+va. Then D(z)=z²+Sz+P and N(z)=Uz+C. Give this arithmetic to the old two-pole tree too, with byte equality to the direct implementation as a control. For the quartet, combine adjacent pair records to produce each old pole's parent and keep their coefficients to compute the projected high terms in F3180. Use them once more for the pair reconstruction at c. No second set of lower sumchecks is needed. Charge the auxiliary memory and all passes. The count of incoming transfer words and the altered challenges differ from the old schedule.

Compare warm tree time, whole warm author time, verification, size and peak residency on the same public v16 pairs in a balanced order. Count each request once per method. Test hypotheses on the ratio of means across requests and show order sensitivity. A worthwhile result requires savings after the cheaper exact control, or a separate concrete benefit such as peak memory. The pilot with extreme signed values is a correctness test only. This experiment changes no inference equations, quality or output acceptance.

The [three-way comparison](../observations/O0214-quartet-proof.md) found a repeatable tree saving after giving the original proof the same paired arithmetic. Keep the early transfer when the measured roughly 60 ms warm saving justifies the extra packet bytes. The separate crossover for a direct-gap attention tree remains open.
