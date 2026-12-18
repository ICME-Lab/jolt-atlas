import Akita.RatioComparison

/-! I0707. Interpolate between the fractional optimum and the real scale. -/
namespace Akita.RayApproach
open Finset RatioDirection RatioScale
variable {I : Type} [Fintype I]

/--
id: F5167
from: [I0684, I0685, I0705, I0707, F4755, F4756, F4758, E05028]
keywords: [monotone penalty, parametric optimum, denominator, scale order]

The two opposing comparisons order the denominators. At equal
scales use the canonical tie rule.
-/
theorem ordered (x h y : I → ℤ) (R p q d : ℤ)
    (c : cert x y R p q) (hd : 0<d) (up : p≤d*q) (near : code x d 1=h) :
    den R h≤den R y := by
  rcases up.eq_or_lt with eq|lt
  · have r := invariant x p q d 1 c.1 hd (by simpa using eq)
    rw [near,c.2.2.2] at r
    rw [r]
  · have m := maximize x y R d 1 hd
    rw [near] at m
    have hq := c.2.1
    apply le_of_mul_le_mul_left _ (sub_pos.mpr lt)
    linear_combination q*m + upper _ _ _ _ _ c h - c.2.2.1

/--
id: F5168
from: [I0684, I0685, I0707, F4755, F4773, E05028]
keywords: [real target, parametric envelope, affine score, loss transfer]

A nearest response at d beats every competitor with a larger
denominator at every real divisor a≥d. Retain the slope gain.
-/
theorem transfer (x h y : I → ℤ) (R d : ℤ) (a : ℝ)
    (hd : 0<d) (ha : 0<a) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (near : code x d 1=h) (order : den R h≤den R y) (le : (d:ℝ)≤a) :
    a*loss x h a+(a-d)*((den R y:ℝ)-den R h)≤a*loss x y a ∧
      loss x h a≤loss x y a := by
  have m := maximize x y R d 1 hd
  rw [near] at m
  have z : ((d*den R h-1*num x h:ℤ):ℝ)≤((d*den R y-1*num x y:ℤ):ℝ) := by
    exact_mod_cast (show d*den R h-1*num x h≤d*den R y-1*num x y by linarith only [m])
  have e (w : I → ℤ) := RatioScale.split x w R d 1 a ha rad
  have fact : a*loss x h a+(a-d)*((den R y:ℝ)-den R h)≤a*loss x y a := by
    have eh := e h
    have ey := e y
    norm_num only [Int.cast_one,one_mul] at eh ey
    norm_num only [one_mul] at z
    linarith only [z,eh,ey]
  refine ⟨fact,le_of_mul_le_mul_left ?_ ha⟩
  exact (le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr le)
    (sub_nonneg.mpr (by exact_mod_cast order)))).trans fact

/--
id: F5169
from: [I0685, I0705, I0707, F4778, F5167, F5168, E05028]
keywords: [relative squared error, intermediate divisor, approach to real normalization]

Any trial between the optimum and the real divisor inherits
the full relative guarantee, even across many cell boundaries.
-/
theorem approach (x h y z : I → ℤ) (R p q b d : ℤ) (a : ℝ)
    (hr : 0<R) (hb : 0<b) (ha : 0<a)
    (base : R^2=Fintype.card I*b^2) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (c : cert x y R p q) (hd : 0<d) (up : p≤d*q) (near : code x d 1=h)
    (le : (d:ℝ)≤a) :
    (4*(b:ℝ)^2-2*b+1)*loss x h a ≤ (4*(b:ℝ)^2+2*b+1)*loss x z a := by
  have k := ordered x h y R p q d c hd up near
  have f := (transfer _ _ _ _ _ _ hd ha rad near k le).2
  have pos : 0≤4*(b:ℝ)^2-2*b+1 := by nlinarith [sq_nonneg (4*(b:ℝ)-1)]
  exact (mul_le_mul_of_nonneg_left f pos).trans
    (RatioComparison.relative _ _ _ _ _ _ _ _ hr hb ha base rad c)

end Akita.RayApproach
