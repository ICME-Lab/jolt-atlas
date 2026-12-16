---
id: I0439
from: [I0001, I0432, I0435, F0058, F2963, F2964, E03027, E03064, E03066]
keywords: [common mass, Q28, public envelope, signed integer, accumulation, exact rounding, field lift]
---

# How much room does the 40-bit projection actually need?

The [conditional lift](I0435-common-mass.md) used 2⁶² as a simple sufficient limit. The unscaled channel envelope can exceed 2³⁴, as seen in [the Q28 replay](../events.md). Raising the public bound requires two arguments, one for the field and one for the signed implementation. A small observed output does not bound intermediate partial sums.

## Field

Take M=2⁶³−2⁴⁸. For |y|≤2²² and a 40-bit remainder r, the integer 2⁴⁰y+r−2³⁹ has magnitude at most 2⁶²+2³⁹≤M. If |x|≤M and these integers have equal residues, [F0058](../Akita/Parity.lean) gives equality because 2M<2⁶⁴−59. F2991 recovers the unique nearest rounding with positive half offset. The public y bound still has to be checked.

## Signed arithmetic

For value channel i write xᵢ=Σⱼ pᵢⱼ vᵢⱼ with nonnegative weights totaling 2²⁸. Let mᵢ bound every |vᵢⱼ|. For a Q12 matrix row w require

    2²⁸ Σᵢ |wᵢ|mᵢ ≤ M,      Σᵢ |wᵢ| ≤ 2²⁵.

F2995 implies Σᵢ |wᵢ| |xᵢ|≤M. In the implementation keep the gate |xᵢ|≤2⁵². For d=2²² the high part is the floor quotient by d and the low part is the nonnegative remainder. F2992 bounds both as signed 32-bit inputs. F2993 expresses each partial dot product as d times the high dot plus the low dot. On any subset of channels the low dot has magnitude at most 2⁴⁷. Hence the high dot after shifting has magnitude at most M+2⁴⁷, the recombined dot at most M and the result after adding the half offset at most M+2³⁹. All fit signed 64 bits by F2994. The check on the final integer is still separate from this public sufficient bound.

[Lean proofs](../Akita/WideEnvelope.lean) and [axioms](../../bench/akita-opening-chain/results/wide-envelope/axioms.log) cover these implications under the stated hypothesis. They do not verify the compiler, a particular GPU kernel, the origin of a weight, any overflow outside the projection or the quality of the inference procedure.
