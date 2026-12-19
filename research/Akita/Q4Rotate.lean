import Akita.Q4ModelSum

/-! I0810. Eliminate both virtual rotary payments exactly, before
the divisor, head checks and word ranges have been established. -/
namespace Akita.Q4Rotate
open Q4Field Q4WordPlane Q4Twist Q4Places Q4Lanes Q4State Finset
open Q4Raw (idx site)
open Q4Packing (Pos Lane)
open scoped Q4Field
noncomputable section

abbrev Range := Fin 360 × Pos × Lane
def pack (u : UnitCell) : Range :=
  (⟨stripe u.1,(sizes u.1).2.2⟩,u.2.1,idx (offset u.1 u.2.2))

/--
id: F6627
from: [I0810, F6081, F6089, F6477]
keywords: [rotary head, stripe, time, Q and K, two intervals, full coverage]

The same permutation covers both 360-plane intervals. The group
number comes from the physical layer order.
-/
theorem full : Function.Bijective pack := by
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  constructor
  · rintro ⟨g,t,i⟩ ⟨h,u,j⟩ e
    simp only [pack,Prod.mk.injEq,Fin.mk.injEq,idx,stripe,offset] at e
    have v : Q4Twist.id g=Q4Twist.id h := by unfold Q4Twist.id; omega
    exact Prod.ext (ids.1 v) (Prod.ext e.2.1 (Fin.ext (show i.val=j.val by omega)))
  simp [UnitCell,Range,Head,Q4Raw.Layer,Q4Attention.Q,Q4Attention.KV,Pos,Lane,J,Q4Head.J]

def order : UnitCell ≃ Range := Equiv.ofBijective pack full
variable (r : Prices) (z : Q4Words.Source)
def weight (p : ℕ) (g : Head) (t : Pos) (i : J) :=
  charge r (p+stripe g) t (idx (offset g i))
def lane (g : Head) (t : Pos) : Weights := ⟨weight r 2480 g t,weight r 1522 g t⟩

/--
id: F6628
from: [I0810, F6457, F6478, F6627]
keywords: [rotation interval, physical price, logical order, paired charges]

A whole interval can be priced in head-major order. Its phase
and time weights are still those of its own half.
-/
theorem rotate (p : ℕ) :
    price r z p 360=∑ g, ∑ t, ∑ i, weight r p g t i*
      inc (z.word (site (p+stripe g) t.val (offset g i))) := by
  let f (u : Range) := charge r (p+u.1.val) u.2.1 u.2.2 *
    inc (z.word (cell (p+u.1.val) u.2.1 u.2.2))
  have a : price r z p 360=∑ u, f u := by
    rw [price,← Fin.sum_univ_eq_sum_range]
    simp only [row,readAt,f,Fintype.sum_prod_type,Function.comp_apply]
  rw [a,← Equiv.sum_comp order,Fintype.sum_prod_type]
  refine sum_congr rfl fun g _ => ?_
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun t _ => sum_congr rfl fun i _ => ?_
  have e : idx t.val=t := Fin.ext (Nat.mod_eq_of_lt t.isLt)
  unfold site
  rw [e]
  rfl

/--
id: F6629
from: [I0810, F6084, F6105, F6476, F6628]
keywords: [head debit, cancellation, exact rotor slots, independent halves]

Only the nine scalar planes remain. Every other rotary charge
is exactly paid by the virtual head contribution.
-/
theorem cancel {k : ℕ} (a : Candidate k) (v : Q4Overlay.Weights)
    (e : v.lane=lane r) (h : Agrees a z) :
    Q4Region.heads r z=Q4Overlay.owed a v+price r z 2840 9 := by
  rw [Q4Region.heads,rotate,rotate,Q4Overlay.owed,e,add_comm (∑ g, ∑ t, ∑ i,
    weight r 1522 g t i*inc (z.word (site (1522+stripe g) t.val (offset g i)))),← sum_add_distrib]
  refine congrArg (fun x : E => x+price r z 2840 9) ?_
  apply sum_congr rfl
  intro g _
  rw [← sum_add_distrib]
  refine sum_congr rfl fun t _ => ?_
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  obtain ⟨b,c⟩ := (h g t).2 i
  unfold lower at c
  unfold upper at b
  rw [b,c]
  rfl

end
end Akita.Q4Rotate
