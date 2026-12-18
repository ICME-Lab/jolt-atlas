import Akita.RatioBox
import Akita.CenteredLift

/-! I0684. Distribution-free bounds using only integers.
Here N is twice the inner product. -/
namespace Akita.RatioAngle
open Finset RatioDirection
variable {I : Type} [Fintype I]

def gap (x h : I → ℤ) (p q : ℤ) (i : I) := q*x i-p*h i
def mass (h : I → ℤ) := ∑ i, |h i|

/--
id: F4765
from: [I0448, I0521, I0684, F3054, F3500, F4755, E04686, E04838]
keywords: [exact energy, mixed moment, norm residual, Pythagorean identity]

The input energy at the certified scale is exactly the target
radius squared plus the squared coordinate rounding error.
-/
theorem energy (x h : I → ℤ) (R p q : ℤ) (c : cert x h R p q) :
    q^2*RatioDirection.norm x = p^2*R^2 + RatioDirection.norm (gap x h p q) := by
  have eq : RatioDirection.norm (gap x h p q) =
      q^2*RatioDirection.norm x-p*(q*num x h-p*RatioDirection.norm h) := by
    simp only [RatioDirection.norm,num,gap,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [eq,c.2.2.1]
  unfold den
  ring

/--
id: F4766
from: [I0446, I0521, I0684, F3039, F3504, F4756, E04838]
keywords: [rounding cell, squared residual, finite width, signed tie]

The full residual budget has one quarter of a squared step
per coordinate, including all ties.
-/
theorem square (x h : I → ℤ) (R p q : ℤ) (c : cert x h R p q) :
    4*RatioDirection.norm (gap x h p q) ≤ Fintype.card I * p^2 := by
  have per (i : I) : 4*(gap x h p q i)^2 ≤ p^2 := by
    have hn := (RadiusCrossing.nearest (q*x i) p (h i) c.1).mp (congrFun c.2.2.2 i)
    have b := mul_nonneg (sub_nonneg.mpr hn.2.le) (show 0 ≤ p+2*(q*x i-p*h i) by omega)
    unfold gap
    linarith only [b]
  simpa only [RatioDirection.norm,← mul_sum,sum_const,card_univ,nsmul_eq_mul] using
    (sum_le_sum (s:=univ) fun i _ => per i)

/--
id: F4767
from: [I0448, I0521, I0684, F3055, F3057, F4754, F4765, F4766, E04841]
keywords: [angular guarantee, squared cosine, dot product, normalized integer direction]

The exact cosine is positive, and the squared tangent of the
angle between the two vectors is at most n over four R squared.
The displayed form clears every square root and denominator.
-/
theorem angle (x h : I → ℤ) (R p q : ℤ) (hr : 0 < R) (c : cert x h R p q) :
    0 < num x h ∧ 16*R^2*RatioDirection.norm x*RatioDirection.norm h ≤
      (4*R^2+Fintype.card I)*(num x h)^2 := by
  have pd := positive R h hr
  have pp := c.1
  have pq := c.2.1
  have hn : 0 ≤ RatioDirection.norm h := sum_nonneg fun _ _ => sq_nonneg _
  have coarse : 4*q^2*RatioDirection.norm x ≤ p^2*(4*R^2+Fintype.card I) := by
    linarith only [energy _ _ _ _ _ c,square _ _ _ _ _ c]
  refine ⟨pos_of_mul_pos_right (c.2.2.1.symm ▸ mul_pos pp pd) pq.le,?_⟩
  apply le_of_mul_le_mul_left _ (show 0 < q^2 by positivity)
  have am : 4*R^2*RatioDirection.norm h ≤ (den R h)^2 := by
    unfold den
    linarith only [sq_nonneg (R^2-RatioDirection.norm h)]
  calc
    _ = 4*R^2*RatioDirection.norm h*(4*q^2*RatioDirection.norm x) := by ring
    _ ≤ (den R h)^2*(p^2*(4*R^2+Fintype.card I)) :=
      mul_le_mul am coarse (by unfold RatioDirection.norm; positivity) (sq_nonneg _)
    _ = (4*R^2+Fintype.card I)*(p*den R h)^2 := by ring
    _ = _ := by rw [← c.2.2.1]; ring

/--
id: F4768
from: [I0521, I0659, I0684, F3039, F3506, F4507, F4765, E04834, E04841]
keywords: [L1 cost, norm interval, histogram bound, integer radius]

The energy deviation is at most the total absolute mass, which
is itself controlled by a scalar quadratic inequality.
-/
theorem budget (x h : I → ℤ) (R p q : ℤ) (c : cert x h R p q) :
    |RatioDirection.norm h-R^2| ≤ mass h ∧
      (mass h)^2 ≤ Fintype.card I * (R^2+mass h) := by
  have id : p*(R^2-RatioDirection.norm h) = ∑ i, 2*(q*x i-p*h i)*h i := by
    have eq : ∑ i, 2*(q*x i-p*h i)*h i = q*num x h-2*p*RatioDirection.norm h := by
      simp only [num,RatioDirection.norm,mul_sum,← sum_sub_distrib]
      exact sum_congr rfl fun _ _ => by ring
    rw [eq,c.2.2.1]
    unfold den
    ring
  have bd : |RatioDirection.norm h-R^2| ≤ mass h := by
    apply le_of_mul_le_mul_left _ c.1
    rw [abs_sub_comm (RatioDirection.norm h)]
    have eq : p*|R^2-RatioDirection.norm h| = |∑ i, 2*(q*x i-p*h i)*h i| := by
      rw [← id,abs_mul,abs_of_pos c.1]
    unfold mass
    rw [eq,mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    have hn := (RadiusCrossing.nearest (q*x i) p (h i) c.1).mp (congrFun c.2.2.2 i)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (abs_le.mpr ⟨hn.1,hn.2.le⟩) (abs_nonneg _)
  have hh := CenteredLift.project univ (fun _ : I => (1:ℤ)) (fun i => |h i|)
    (mass h) 1 0 (Fintype.card I) (R^2+mass h) (by simp [mass]) (by simp)
    (by simp only [sq_abs]; change RatioDirection.norm h ≤ _; linarith [(abs_le.mp bd).2])
  exact ⟨bd,by simpa only [one_mul,sub_zero] using hh⟩

/--
id: F4769
from: [I0684, F4509, F4768, E04834, E04841]
keywords: [scalar envelope, mass estimate, absolute code bound, aggregate upper charge]

A single next-integer check suffices for a uniform mass bound.
-/
theorem ceiling (x h : I → ℤ) (R p q B : ℤ) (c : cert x h R p q)
    (large : (Fintype.card I:ℤ) ≤ 2*(B+1))
    (next : Fintype.card I * (R^2+(B+1)) < (B+1)^2) : mass h ≤ B := by
  by_contra! bad
  have prod := mul_nonneg (show 0 ≤ mass h-(B+1) by omega)
    (show 0 ≤ mass h+(B+1)-Fintype.card I by omega)
  linarith only [next,prod,(budget _ _ _ _ _ c).2]

end Akita.RatioAngle
