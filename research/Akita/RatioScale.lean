import Akita.RatioPenalty
import Akita.DeltaEnergy

/-! I0685. Compare with the exact real divisor a. -/
namespace Akita.RatioScale
open Finset RatioDirection RatioAngle
noncomputable section
variable {I : Type} [Fintype I]

def loss (x z : I → ℤ) (a : ℝ) := ∑ i, ((x i:ℝ)/a-(z i:ℝ))^2

/--
id: F4773
from: [I0448, I0685, F3055, F4765, E04686, E04848]
keywords: [real divisor, excess loss, normalized target, square expansion]

The cost at the continuous target splits into the denominator
price and the exact integer shortfall at any rational trial.
-/
theorem split (x z : I → ℤ) (R p q : ℤ) (a : ℝ) (ha : 0 < a)
    (rad : a^2*R^2=(RatioDirection.norm x:ℝ)) :
    (q:ℝ)*a*loss x z a = (q*a-p)*den R z+((p*den R z-q*num x z:ℤ):ℝ) := by
  have expansion : a^2*loss x z a =
      (RatioDirection.norm x:ℝ)-a*num x z+a^2*RatioDirection.norm z := by
    unfold loss RatioDirection.norm num
    push_cast
    simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    field_simp
    ring
  rw [← rad] at expansion
  apply mul_left_cancel₀ ha.ne'
  unfold den
  push_cast
  linear_combination (q:ℝ) * expansion

/--
id: F4774
from: [I0448, I0685, F4765, F4766, E04838, E04848]
keywords: [scale deviation, radial displacement, rounding energy, normalized length]

The continuous divisor is at least the certified rational one.
The relative displacement is bounded uniformly over nonzero inputs.
-/
theorem offset (x h : I → ℤ) (R p q : ℤ) (a : ℝ) (hr : 0 < R) (ha : 0 < a)
    (rad : a^2*R^2=(RatioDirection.norm x:ℝ)) (c : cert x h R p q) :
    0 ≤ q*a-p ∧ 8*(R:ℝ)^2*(q*a-p) ≤ Fintype.card I*(p:ℝ) := by
  have en : (q:ℝ)^2*RatioDirection.norm x =
      (p:ℝ)^2*R^2+RatioDirection.norm (gap x h p q) := by
    exact_mod_cast energy _ _ _ _ _ c
  rw [← rad] at en
  have lo : (0:ℝ) ≤ RatioDirection.norm (gap x h p q) := by
    exact_mod_cast (show 0 ≤ RatioDirection.norm (gap x h p q) from
      sum_nonneg fun _ _ => sq_nonneg _)
  have hi : 4*(RatioDirection.norm (gap x h p q):ℝ) ≤ Fintype.card I*(p:ℝ)^2 := by
    exact_mod_cast square _ _ _ _ _ c
  have pp : (0:ℝ) < p := by exact_mod_cast c.1
  have pq : (0:ℝ) < q := by exact_mod_cast c.2.1
  have nr : 0 ≤ q*a-p := by
    apply nonneg_of_mul_nonneg_left _ (show 0 < ((q:ℝ)*a+p)*R^2 by positivity)
    linarith only [en,lo]
  refine ⟨nr,?_⟩
  apply le_of_mul_le_mul_left _ pp
  linarith only [en,hi,sq_nonneg (((q:ℝ)*a-p)*R)]

/--
id: F4775
from: [I0684, I0685, F4754, F4765, E04838, E04848]
keywords: [continuous normalization, exact square root, positive input energy]

The usual real Euclidean divisor is well-defined under the certificate.
-/
theorem realDivisor (x h : I → ℤ) (R p q : ℤ) (hr : 0 < R) (c : cert x h R p q) :
    let a := Real.sqrt (RatioDirection.norm x) / R
    0 < a ∧ a^2*R^2=(RatioDirection.norm x:ℝ) := by
  have nx : 0 < RatioDirection.norm x := by
    have pp := c.1
    have gap0 : 0 ≤ RatioDirection.norm (gap x h p q) := sum_nonneg fun _ _ => sq_nonneg _
    have prod : 0 < q^2*RatioDirection.norm x := by
      rw [energy _ _ _ _ _ c]
      positivity
    exact pos_of_mul_pos_right prod (sq_nonneg _)
  have pos : (0:ℝ) < RatioDirection.norm x := by exact_mod_cast nx
  have posR : (0:ℝ) < R := by exact_mod_cast hr
  dsimp only
  refine ⟨by positivity,?_⟩
  rw [div_pow,Real.sq_sqrt pos.le]
  field_simp

/--
id: F4776
from: [I0685, F4774, E04848]
keywords: [RMS divisor, relative scale gap, fixed point precision]

An RMS target b has a relative scale gap at most one over
eight b squared, independently of the number of coordinates.
-/
theorem drift (x h : I → ℤ) (R p q b : ℤ) (a : ℝ) (hr : 0 < R) (ha : 0 < a)
    (base : R^2=Fintype.card I*b^2) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (c : cert x h R p q) : 0 ≤ q*a-p ∧ 8*(b:ℝ)^2*(q*a-p) ≤ p := by
  have n : (0:ℝ) < Fintype.card I := by
    have nc : 0 < (Fintype.card I:ℤ) :=
      pos_of_mul_pos_left (by rw [← base]; positivity) (sq_nonneg b)
    exact_mod_cast nc
  have eq : (R:ℝ)^2=Fintype.card I*(b:ℝ)^2 := by exact_mod_cast base
  obtain ⟨lo,hi⟩ := offset _ _ _ _ _ _ hr ha rad c
  rw [eq] at hi
  refine ⟨lo,le_of_mul_le_mul_left ?_ n⟩
  linarith only [hi]

end
end Akita.RatioScale
