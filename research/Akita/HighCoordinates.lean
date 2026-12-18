import Akita.MatrixTerminal
import Akita.ModelExtentGrid

/-! I0722. The native roots must bind all physical readings. All masks,
edits and deferred linear terms use the same committed trace. -/
namespace Akita.HighCoordinates
open Finset DeferredUpdates
noncomputable section
variable {F I J T G : Type} [Field F]

/--
id: F5470
from: [I0722, F4380, F4385, E05188]
keywords: [delayed Value, high coordinates, quadratic reduction, double corner]

A summand omitted through a cubic column check and the subsequent
quadratic slot check is scaled by both corners, even when either vanishes.
-/
theorem corners (cols : List (F × F × F × F)) (slots : List (F × F × F)) (g d y : F) :
    let c := fun (u : F) => cols.foldl
      (fun w t => TileStars.step w t.2.1 t.2.2.1 t.2.2.2 t.1) u
    let b := fun (u : F) => slots.foldl (fun w t => nextClaim w t.2.1 t.2.2 t.1) u
    let corner := fun (a : List F) => QuotientReads.weight a (2^a.length-1)
    b (c (g+d*y)) = b (c g) +
      (corner (slots.map Prod.fst)*corner (cols.map Prod.fst)*d)*y := by
  dsimp only
  rw [MatrixTerminal.values, MatrixTerminal.linearRows]
  ring

/--
id: F5471
from: [I0722, E05188]
keywords: [physical tile, tied embedding, transposed selector, alias, repeated read]

A read can contribute to two physical slots. Multiple reads can hit
one slot. In either case accumulate all contributions before the fold.
-/
theorem scatter [Fintype I] [Fintype J] [DecidableEq J] (a b : I → J)
    (x z : I → F) (w : J → F) :
    (∑ j, w j * ∑ i, ((if a i = j then x i else 0) +
        (if b i = j then z i*x i else 0))) =
    ∑ i, (w (a i) + z i*w (b i))*x i := by
  simp only [mul_sum,mul_add]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_add_distrib]
  simp only [mul_ite,mul_zero,sum_ite_eq,mem_univ,if_true]
  ring

variable [Fintype G] [Fintype I] [Fintype T]

/--
id: F5472
from: [I0722, F3907, E05188]
keywords: [packed model, affine selector, physical opening, shared trace, deferred read]

After the common high rounds, combine a corrected group projection with
a deferred affine functional. No division by a physical value is needed.
-/
theorem readback (s : I → F) (y : G → F) (c a : G → I → F)
    (p : G → I → T → F) (x v : T → F) (d k : F) :
    let w := fun g => y g + ∑ i, s i * c g i
    (∑ g, w g * ∑ i, s i * (a g i + ∑ t, p g i t * x t)) +
        d*(k + ∑ t, v t*x t) =
      ((∑ g, w g * ∑ i, s i * a g i) + d*k) +
        ∑ t, ((∑ g, w g * ∑ i, s i*p g i t) + d*v t)*x t := by
  intro w
  have e := ModelExtentGrid.terminal s y c a p x
  change (∑ g, w g * ∑ i, s i * (a g i + ∑ t, p g i t * x t)) =
    (∑ g, w g * ∑ i, s i * a g i) +
        ∑ t, (∑ g, w g * ∑ i, s i*p g i t)*x t at e
  rw [e]
  simp only [mul_add,add_mul,sum_add_distrib,mul_sum,mul_assoc]
  ring

/--
id: F5473
from: [I0722, F4389, E05188]
keywords: [late scalar, affine readback, conditional error, trace combination]

For fixed authenticated reads, two distinct values of the late challenge
cannot merge two discrepancies unless both original obligations hold.
-/
theorem bind (x old new : T → F) (g h b u v : F) (hne : u ≠ v)
    (p : g + u*(h-b) = ∑ t, (old t + u*new t)*x t)
    (q : g + v*(h-b) = ∑ t, (old t + v*new t)*x t) :
    g = (∑ t, old t*x t) ∧ h = b + (∑ t, new t*x t) := by
  simp only [add_mul,sum_add_distrib,mul_assoc,← mul_sum] at p q
  by_contra! bad
  apply hne
  apply MatrixTerminal.late (g - ∑ t, old t*x t) (h - (b+∑ t, new t*x t)) u v
  · by_cases hz : g = ∑ t, old t*x t
    · exact Or.inr (sub_ne_zero.mpr (bad hz))
    · exact Or.inl (sub_ne_zero.mpr hz)
  · linear_combination p
  · linear_combination q

/--
id: F5474
from: [I0722, E05188]
keywords: [trace projection, signed bias, sparse correction, plane coefficient]

Zero-extended planes get no offset. Only a single physical evaluation is
required if the full projected coefficient and offset are recomputable.
-/
theorem trace (s w a b k : I → F) (y : F) (hy : y = ∑ i, s i*w i) :
    (∑ i, s i*(w i+a i+b i))*(∑ i, s i*k i) =
      (y+∑ i, s i*(a i+b i))*(∑ i, s i*k i) := by
  simp only [hy,mul_add,sum_add_distrib,add_assoc]

/--
id: F5475
from: [I0722, E05188]
keywords: [high coordinates, conditional degree, transcript length, physical tile count]

Counts for the 737 and 479 plane endpoints, and for four groups of
512-square model tiles. The first equality excludes any native variation.
-/
theorem ledger :
    ((737+2*479) - ((2*10+1)+(2*9+1)))*16 = 26480 ∧
    2*10+2*9 = 38 ∧ 36*385+5*297 = 15345 ∧
    3*2^30 < 15345*512^2 ∧ 15345*512^2 ≤ 4*2^30 ∧
    (15345 - (4+2*12))*16 = 245072 := by norm_num

end
end Akita.HighCoordinates
