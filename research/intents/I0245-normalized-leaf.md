---
id: I0245
from: [I0001, I0181, I0195, I0201, I0227, I0230, I0235, I0243, I0244, E02023]
keywords: [LogUp-GKR, fraction tree, normalized leaf, layer scale, shared input, routed gate, model point, denominator]
---

# Can scaling the entire fraction leaf preserve the shared input families?

The [aligned low key](I0244-aligned-shift.md) is L = t(Z+h) − bG. A direct denominator z−L gives coefficient −t on the model product. In routed layers the gate and up matrices have different shifts, hence different t. They share one physical input, but two different layer projections of it would cost a second collection of 15 folded vectors in the [current layout](I0230-single-root.md).

The [fraction argument](I0181-chunked-residues.md) needs the correct ratio at the root and the correct two coordinates at every leaf. For public nonzero t use the ordered numerator and denominator

    (t⁻¹, t⁻¹ z − Z − h + b t⁻¹ G).

Both coordinates are rescaled. The ratio is the original reciprocal. At the last point the coefficient on Z is now independent of the layer shift, so the gate and up can use the same layer and expert projection. The correction uses a separate known coefficient on each packed key. The numerator depends only on the public layout. Use the same normalization on every live position and specify zero padding separately. Check how replacing an all-one numerator changes the lowest tree level and audit any optimization that depended on constant numerators. A new transcript must bind the convention and the actual scaled roots.

Test whether the gain survives the common row and time point. Keep the class multipliers of [I0243](I0243-virtual-low.md), including equal weights on both down contributions. Absorb any remaining role factors in the unmixed model projections or the local inputs. Check the effect on storage, peer data, prover work and lookup soundness. No table read or challenge may be chosen retroactively.
