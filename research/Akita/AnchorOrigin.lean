import Akita.AnchoredCorrection

/-! I0771. Eliminate the first current weight and keep the
correction sparse. All identities use doubled pre-round outputs. -/
namespace Akita.AnchorOrigin
open Finset OddTotal RoundTie
variable {I F : Type*} [Fintype I] [DecidableEq I]

section
variable [CommRing F]
def current (a : I) (C : F) (d t : I → F) (i : I) : F :=
  2*d i + if i=a then C-(∑ j, (2*d j+t j)) else 0

/--
id: F5740
from: [I0771, F5732, E05448]
keywords: [anchor mass, doubled current, affine elimination, odd total]

The anchor satisfies the fixed total over the complete ordinary
row for all raw vectors, including positions above the diagonal.
-/
theorem total (a : I) (C : F) (d t : I → F) :
    (∑ i, (current a C d t i+t i)) = C := by
  simpa only [current,AnchoredCorrection.fill,add_assoc,add_comm,add_left_comm]
    using AnchoredCorrection.total a C d t

/--
id: F5741
from: [I0771, F5733, F5740]
keywords: [omitted current key, completeness, untrusted coefficients]

All good pairs of label vectors are represented with no current
entry at the anchor.
-/
theorem preimage (a : I) (C : F) (e t : I → F)
    (h : (∑ i, (2*e i+t i)) = C) :
    current a C (fun i => if i=a then 0 else e i) t = fun i => 2*e i := by
  have eq : (∑ i, (2*(if i=a then 0 else e i)+t i)) = C-2*e a := by
    rw [← h]
    have erase (i : I) : 2*(if i=a then 0 else e i)+t i =
        2*e i+t i-(if i=a then 2*e a else 0) := by
      by_cases hi : i=a <;> simp [hi]
    simp only [erase,sum_sub_distrib]
    simp
  funext i
  rw [current,eq]
  by_cases hi : i=a <;> simp [hi]

/--
id: F5742
from: [I0771, F5734, F5740]
keywords: [common origin, linear functional, gauge, anchor weight]

Any two linear functions of the projected current and the
correction use the same additive shift on both key vectors.
-/
theorem linear (a : I) (C : F) (d t U W : I → F) :
    (∑ i, (current a C d t i * U i + t i * W i)) =
    C * U a + ∑ i, (2*d i*(U i-U a) + t i*(W i-U a)) := by
  let R := C-(∑ j, (2*d j+t j))
  have h (i : I) :
      current a C d t i * U i + t i * W i =
      2*d i*U i+t i*W i+(if i=a then R*U a else 0) := by
    by_cases hi : i=a <;> simp [current,hi,R]
    ring
  simp only [h,sum_add_distrib,sum_ite_eq',mem_univ,if_true]
  dsimp [R]
  rw [sub_mul,sum_mul,← add_sub_assoc,add_comm _ (C * U a),add_sub_assoc,
    ← sum_add_distrib,← sum_sub_distrib,← sum_add_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F5743
from: [I0771, F4135, F5666, F5742, E05448]
keywords: [two columns, value projection, dense terminal, anchored current]

The ordinary centered value and one label projection contract
to a row constant and two products per record of either type.
J is the orientation multiplier. D is the diagonal value.
-/
theorem combined (a : I) (M B D J X r s : F) (d t V Y : I → F) :
    2*M*B*D +
      (∑ i, (B * current a (2*M+1) d t i * (V i-D) +
        J*X*Y i*(r*current a (2*M+1) d t i+2*s*t i))) =
    B*((2*M+1)*V a-D) + (2*M+1)*r*J*X*Y a +
      ∑ i, (2*d i*(B*(V i-V a) + J*X*(r*(Y i-Y a))) +
        t i*(B*(D-V a) + J*X*(2*s*Y i-r*Y a))) := by
  let U := fun i => B*(V i-D)+J*X*Y i*r
  let W := fun i => J*X*Y i*(2*s)
  have h (i : I) (x : F) :
      B*x*(V i-D)+J*X*Y i*(r*x+2*s*t i) = x*U i+t i*W i := by
    dsimp [U,W]
    ring
  simp only [h]
  rw [linear,← add_assoc]
  congr 1
  · dsimp [U]
    ring
  refine sum_congr rfl fun i _ => ?_
  dsimp [U,W]
  ring

/--
id: F5744
from: [I0771, F5734, E05447]
keywords: [three columns, joined record, aligned slopes, shared orientation]

For the joined alternative, project the correction and retain
the current value. Each record uses three matched products.
-/
theorem joined (a : I) (C B D J X r s : F) (e d V Y : I → F) :
    (∑ i, (e i * B * (V i-D) +
      J*X*Y i*(r*e i+s*AnchoredCorrection.fill a C e d i))) =
    C*s*J*X*Y a +
      ∑ i, (e i*(-B*D+J*X*(r-2*s)*Y a) +
        e i*B*V i + (r*e i+s*d i)*J*X*(Y i-Y a)) := by
  rw [sum_add_distrib,AnchoredCorrection.contract,add_assoc (C*s*(J*X)*Y a),
    add_left_comm _ (C*s*(J*X)*Y a),
    ← sum_add_distrib,← sum_add_distrib]
  congr 1
  · ring
  refine sum_congr rfl fun i _ => ?_
  ring
end

/--
id: F5745
from: [I0771, F5707, F5735, F5740]
keywords: [integer recovery, admissible scatter, crossing, doubled current]

The genuine table fixes the doubled current and supplies an
admissible correction. The projected field total then suffices.
-/
theorem crossing (a : I) (e f t : I → ℤ) (M B : ℤ) (d : I → ZMod P)
    (nonneg : ∀ i, 0 ≤ e i) (cap : ∀ i, f i ≤ B)
    (allowed : ∀ i, 0 ≤ t i ∧ t i ≤ 2*(f i-e i))
    (size : |2*M+1| ≤ (Fintype.card I:ℤ)*(2*B))
    (small : 2*((Fintype.card I:ℤ)*(2*B)) < (P:ℤ))
    (hit : ∀ i, 2*(e i : ZMod P) =
      current a ((2*M+1:ℤ) : ZMod P) d (fun j => (t j : ZMod P)) i) :
    (∑ i, e i) ≤ M ∧ M < ∑ i, f i := by
  apply OddTotal.lift e f (fun i => 2*e i+t i) M B nonneg cap _ size small
  · rw [Int.cast_sum]
    simp only [Int.cast_add,Int.cast_mul,Int.cast_ofNat,hit]
    exact total a _ _ _
  · intro i
    have h := allowed i
    dsimp only
    omega
end Akita.AnchorOrigin
