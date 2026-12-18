import Akita.DenseExamples

/-! I0712. The exact best score subject to keeping a subset is
realizable using only zero or one outward increment per position. -/
namespace Akita.OutwardPair
open Finset RatioDirection RatioBracket KeepPrice
open RadiusCrossing (rn nearest)
variable {I : Type} [Fintype I]

def legal (R h k : ℤ) :=
  |h|≤R ∧ |k|≤R ∧ (k=h ∨ (0<h ∧ k=h+1) ∨ (h≤0 ∧ k=h-1))

/--
id: F5299
from: [I0705, I0712, F3039, F4760, F5125, F5132, E05090]
keywords: [axis cap, prior endpoint, adjacent scale, coordinate magnitude]

The upper test bounds even the nearest prior coordinate by the
radius when a exceeds twice the radius.
-/
theorem cap (x h : I → ℤ) (R a : ℤ) (hr : 0<R) (ha : 2*R<a)
    (now : code x (a+1) 1=h) (up : score x h R (a+1)≤0) (i : I) :
    |rn (x i) a|≤R := by
  have pos : 0<a := by omega
  have b := RatioBox.axis x R (a+1) 1 hr
    (fun z _ => ceiling x h R (a+1) (by omega) now up z) i
  rw [one_mul,abs_le] at b
  have v := (nearest (x i) a _ pos).mp rfl
  rw [abs_le]
  constructor
  · by_contra! e
    have z := mul_le_mul_of_nonneg_left (show rn (x i) a≤ -R-1 by omega) pos.le
    linarith only [b.1,v.2,z,ha]
  · by_contra! e
    have z := mul_le_mul_of_nonneg_left (show R+1≤rn (x i) a by omega) pos.le
    linarith only [b.2,v.1,z,ha]

/--
id: F5300
from: [I0705, I0712, F5128, F5132, F5280, F5299, E05086, E05090]
keywords: [binary change, prior cap, strict gains, sign convention]

Choosing the prior value only for strictly positive improvement
keeps both values in the radius and determines the step sign.
-/
theorem pair (x h k : I → ℤ) (R a : ℤ) (hr : 0<R) (ha : 2*R<a)
    (now : code x (a+1) 1=h) (up : score x h R (a+1)≤0) (best : code x a 1=k)
    (i : I) (gain : 0<cost (x i) a (k i) (h i)) : legal R (h i) (k i) := by
  have p : 0<a := by omega
  have cur : rn (x i) (a+1)=h i := by simpa [code] using congrFun now i
  have prev : rn (x i) a=k i := by simpa [code] using congrFun best i
  have b := bounded x h R (a+1) hr (by omega) now up i
  have old := cap x h R a hr ha now up i
  have jump := SharpJump.bound (x i) a (a+1) R 1 p (by omega)
    (cur.symm ▸ b) (by simp; omega)
  rw [prev] at old
  rw [cur,prev] at jump
  refine ⟨b,old,Or.inr ?_⟩
  rcases JumpPrice.outward _ _ _ _ p cur jump gain with ⟨v,e,_⟩|⟨v,e,_⟩
  · exact .inl ⟨v,e⟩
  · exact .inr ⟨v,e⟩

/--
id: F5301
from: [I0712, F5128, F5275, F5276, F5277, F5300, E05086]
keywords: [best subset, binary predecessor, ties stay, additive price]

For any prescribed set of unchanged coordinates a legal binary
choice attains the best constrained score. It dominates the current
direction at the prior scale.
-/
theorem trim (x h k : I → ℤ) (R a : ℤ) (hr : 0<R) (ha : 2*R<a)
    (now : code x (a+1) 1=h) (up : score x h R (a+1)≤0) (best : code x a 1=k)
    (s : Finset I) :
    ∃ z, (∀ i ∈ s, z i=h i) ∧ (∀ i, legal R (h i) (z i)) ∧
      score x k R a-score x z R a=(∑ i ∈ s, cost (x i) a (k i) (h i)) ∧
      score x h R a≤score x z R a ∧ score x z R a≤score x k R a := by
  classical
  let f (i : I) := cost (x i) a (k i) (h i)
  have nn (i : I) : 0≤f i := nonneg _ _ _ _ (by omega : 0<a)
    (by simpa [code] using congrFun best i)
  let z (i : I) := if i ∈ s ∨ f i=0 then h i else k i
  have eq : score x k R a-score x z R a=∑ i ∈ s, f i := by
    have e (i : I) : cost (x i) a (k i) (z i)=if i ∈ s then f i else 0 := by
      unfold z
      by_cases hs : i ∈ s
      · simp [hs,f]
      by_cases hh : f i=0
      · simp [hs,hh]
        exact hh
      · simp [hs,hh,cost]
    simp only [diff,e,← sum_filter,filter_mem_eq_inter,univ_inter]
  refine ⟨z,fun i hi => if_pos (.inl hi),?_,eq,?_,?_⟩
  · intro i
    unfold z
    split
    · have b := bounded x h R _ hr (by omega) now up i
      exact ⟨b,b,.inl rfl⟩
    · next h0 => exact pair _ _ _ _ _ hr ha now up best i (lt_of_le_of_ne (nn i) (Ne.symm (not_or.mp h0).2))
  · have e : (∑ i ∈ s, f i)≤score x k R a-score x h R a := by
      rw [diff]
      exact sum_le_sum_of_subset_of_nonneg (f:=f) (subset_univ _) fun i _ _ => nn i
    omega
  · have b := sum_nonneg (s:=s) fun i _ => nn i
    omega

end Akita.OutwardPair
