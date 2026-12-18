import Akita.CeilingGuard

/-! I0706. Lift the virtual low before the guard, then recover
the second score by a short difference, even on the extra corner. -/
namespace Akita.CeilingWitness
open Finset RatioDirection RatioBracket TernaryCell TernaryRow CeilingEnergy
open RoundTie (P)
open SharedDivisor (low)

def visible (x s u d c r : ℤ) :=
  word s ∧ word u ∧ ∃ l, word l ∧ ((tail x (now s) u d c r : ℤ) : ZMod P)=(l : ZMod P)

/--
id: F5160
from: [I0659, I0699, I0705, I0706, F4510, F5004, F5134, F5136, F5138, E05019]
keywords: [virtual low, signed source, modular rounding, word membership]

A source bound and the word ranges lift the affine low independently of the scores.
-/
theorem source (x s u d c r : ℤ) (pos : 0<d) (hi : d≤3340646626)
    (bound : |x|≤2^62) (ok : plan d c r) :
    visible x s u d c r ↔ cell x s u d c r := by
  refine ⟨?_,fun h => ⟨h.1,h.2.1,_,h.2.2,rfl⟩⟩
  rintro ⟨w,v,l,b,eq⟩
  let y := x-tail x (now s) u d c r+l
  have same : (x : ZMod P)=(y : ZMod P) := by
    unfold y
    rw [Int.cast_add,Int.cast_sub,eq,sub_add_cancel]
  have lowY : tail y (now s) u d c r=l := by unfold y tail; ring
  have t := (rounding y (now s) d c r pos ok).mpr ⟨u,v,lowY.symm ▸ b⟩
  have near := (RadiusCrossing.nearest _ _ _ pos).mp t
  have cap := abs_le.mp (ranges s w).1
  have lim : |y|≤2^46 := by
    rw [abs_le]
    constructor <;> linarith only [near.1,near.2,hi,
      mul_le_mul_of_nonneg_left cap.1 pos.le,mul_le_mul_of_nonneg_left cap.2 pos.le]
  have e : x=y := by
    apply CenteredLift.distance _ _ 1 0 (by decide) same
    norm_num [P]
    omega
  exact ⟨w,v,by rw [e,lowY]; exact b⟩

/--
id: F5161
from: [I0705, I0706, F5129, F5134, F5153, E05019]
keywords: [second direction, corner, denominator, score slack]

The lower witness has a short denominator after the upper score passes.
-/
theorem priorBound (x s : Row) (d : ℤ) (pos : 0<d)
    (valid : ∀ i, word (s i)) (rounds : code x d 1=current s)
    (pass : score x (current s) 8192 d≤0) : den 8192 (prior s)≤201860096 := by
  have each (i : Fin 1024) : (prior s i)^2≤2*(current s i)^2+8 := by
    obtain ⟨_,l,u,_⟩ := ranges _ (valid i)
    have j : |prior s i-current s i|≤2 := abs_le.mpr ⟨(by decide : (-2:ℤ)≤ -1).trans l,u⟩
    have p := pow_le_pow_left₀ (abs_nonneg _) j 2
    rw [sq_abs] at p
    linarith only [p,sq_nonneg (2*current s i-prior s i)]
  have agg := sum_le_sum (s:=univ) fun i _ => each i
  rw [sum_add_distrib,← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at agg
  have top := (CeilingEnergy.upper x _ _ pos rounds pass).1
  unfold den RatioDirection.norm
  unfold RatioDirection.norm at top
  norm_num at agg
  linarith only [agg,top]

/--
id: F5162
from: [I0521, I0705, I0706, F3503, F5129, E05019]
keywords: [adjacent score, change vector, denominator, short difference]

The shared large moment cancels from the difference of the two scores.
-/
theorem change {I : Type} [Fintype I] (x h k : I → ℤ) (R d : ℤ) :
    score x k R (d-1)-score x h R d-den R k =
      ∑ i, (k i-h i)*(2*(x i-d*h i)-d*(k i-h i)) := by
  have e : num x k-num x h-d*(RatioDirection.norm k-RatioDirection.norm h) =
      ∑ i, (k i-h i)*(2*(x i-d*h i)-d*(k i-h i)) := by
    simp only [num,RatioDirection.norm,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [← e]
  unfold score den
  ring

/--
id: F5163
from: [I0521, I0659, I0705, I0706, F3039, F4510, F5134, F5155, F5161, F5162, E05019]
keywords: [predecessor lift, score difference, short correction, signed ties]

A single upper lift is enough for the lower equality as well.
No support or nearest condition on the predecessor is assumed.
-/
theorem lower (x s : Row) (d v w : ℤ) (pos : 0<d) (hi : d≤3340646626)
    (valid : ∀ i, word (s i)) (rounds : code x d 1=current s)
    (hv : low W v) (hw : low W w) (up : -score x (current s) 8192 d=v)
    (eq : ((score x (prior s) 8192 (d-1)-1 : ℤ) : ZMod P)=(w : ZMod P)) :
    score x (prior s) 8192 (d-1)-1=w := by
  let j (i : Fin 1024) := prior s i-current s i
  have per (i : Fin 1024) : |j i*(2*(x i-d*current s i)-d*j i)|≤6*d := by
    obtain ⟨_,l,u,_⟩ := ranges _ (valid i)
    have lim : |j i|≤2 := abs_le.mpr ⟨(by decide : (-2:ℤ)≤ -1).trans l,u⟩
    have e := congrFun rounds i
    simp only [code,one_mul] at e
    have near := (RadiusCrossing.nearest _ _ _ pos).mp e
    have absj : |d*j i|≤d*2 := by
      rw [abs_mul,abs_of_pos pos]
      exact mul_le_mul_of_nonneg_left lim pos.le
    have h : |2*(x i-d*current s i)-d*j i|≤3*d := by
      rw [abs_le] at absj ⊢
      omega
    rw [abs_mul]
    exact (mul_le_mul lim h (abs_nonneg _) (by decide)).trans_eq (by ring)
  have delta := (abs_sum_le_sum_abs _ _).trans (sum_le_sum (s:=univ) fun i _ => per i)
  simp only [j,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at delta
  rw [← change x (current s) (prior s) 8192 d] at delta
  have b := priorBound x s d pos valid rounds (by have := hv.1; omega)
  have n := positive 8192 (prior s) (by decide)
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  unfold low W at hv hw
  norm_num [P,abs_of_nonneg hw.1]
  rw [abs_le] at delta
  rw [← lt_sub_iff_add_lt,abs_lt]
  omega

end Akita.CeilingWitness
