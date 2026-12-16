import Akita.ProductGrid

/-! I0413. Sorted crossings and bounds for the integer rank-one sweep. -/
namespace Akita.GridSweep
open Finset

/--
id: F2744
from: [I0413, I0412, E02851]
keywords: [sign alignment, magnitude, integer box, outer product]

Matching signs separately cannot hurt any entry of a product. -/
theorem align (g h a b D : ℝ) (hd : 0 ≤ D) :
    (|g| * |h| - D * |a| * |b|)^2 ≤ (g*h - D*a*b)^2 := by
  have u := abs_abs_sub_abs_le_abs_sub (g*h) (D*a*b)
  rw [abs_mul g h, abs_mul (D*a) b, abs_mul D a, abs_of_nonneg hd] at u
  exact sq_le_sq.mpr u

/--
id: F2745
from: [I0413, F2742, E02849]
keywords: [integer box, breakpoint, nearest integer, saturation]

Two marginal inequalities suffice even for a clipped endpoint. -/
theorem clipped (x : ℝ) (a k cap : ℕ) (hk : k ≤ cap)
    (lo : a = 0 ∨ 2*(a : ℝ) - 1 ≤ 2*x)
    (hi : a = cap ∨ 2*x < 2*(a : ℝ) + 1) :
    ((a : ℝ) - x)^2 ≤ ((k : ℝ) - x)^2 := by
  rcases lt_trichotomy k a with lt | eq | gt
  · have L := lo.resolve_left (by omega)
    have step : (k : ℝ) + 1 ≤ a := by exact_mod_cast lt
    nlinarith [mul_nonneg (show 0 ≤ (a : ℝ) - k by linarith)
      (show 0 ≤ 2*x - (k : ℝ) - a by linarith)]
  · rw [eq]
  · have H := hi.resolve_left (by omega)
    have step : (a : ℝ) + 1 ≤ k := by exact_mod_cast gt
    nlinarith [mul_nonneg (show 0 ≤ (k : ℝ) - a by linarith)
      (show 0 ≤ (k : ℝ) + a - 2*x by linarith)]

/--
id: F2746
from: [I0413, F2743, E02854]
keywords: [sweep, ridge penalty, monotone scale, prefix ratio]

After a crossing exceeds the current energy-to-alignment ratio, the
opposite scale decreases weakly and the comparison holds at the next
crossing. The current energy may include a fixed nonnegative penalty. -/
theorem step (R H e h f k : ℝ) (hr : 0 < R) (hh : 0 < h) (he : 0 ≤ e)
    (hk : 0 ≤ k) (hH : 0 ≤ H) (now : h*R ≤ e*H) (next : k*e ≤ f*h) :
    (H+h)/(R+e) ≤ H/R ∧ k*(R+e) ≤ f*(H+h) := by
  refine ⟨(div_le_div_iff₀ (by linarith) hr).mpr (by nlinarith), ?_⟩
  apply le_of_mul_le_mul_left _ hh
  linear_combination k * now + (H+h) * next

/--
id: F2747
from: [I0413, F2739, E02854]
keywords: [square completion, integer bound, branch and bound, Frobenius norm]

Fix the energy and alignment of the swept vector. Completing squares
bounds the signed score for every choice of the integer companion. -/
theorem completion {ι : Type} [Fintype ι] (g a : ι → ℤ) (D R H : ℤ) :
    0 ≤ D*R*(D*R*(∑ i, a i ^ 2) - 2*H*(∑ i, g i * a i)) +
      H^2*(∑ i, g i ^ 2) := by
  simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
  exact sum_nonneg fun i _ => by nlinarith only [sq_nonneg (D*R*a i-H*g i)]

/--
id: F2748
from: [I0413, F2747, E02854]
keywords: [integer ceiling, pruning, rank one, lower bound]

An upper integer bound on the alignment squared divided by energy can
exclude any improvement over the best known signed score. -/
theorem discard (D R H G T cost best : ℤ) (hd : 0 < D) (hr : 0 < R)
    (hg : 0 ≤ G) (ceil : H^2 ≤ T*R) (cut : G*T ≤ -best*D)
    (sq : 0 ≤ D*R*cost + H^2*G) : best ≤ cost := by
  apply le_of_mul_le_mul_left _ (mul_pos hd hr)
  linear_combination G * ceil + R * cut + sq

/--
id: F2749
from: [I0413, I0160, E00387, E00399, E02851]
keywords: [reciprocal, RMSNorm, signed range, Q14, overflow]

The unscaled product of a Q10 input and the rounded reciprocal fits
within 28 magnitude bits under the stated signed input cap. -/
theorem reciprocal (x d r : ℤ) (cap : |x| ≤ 2^23) (root : 5*|x| ≤ d)
    (nonneg : 0 ≤ r) (rounded : 2*d*r ≤ 2*2^30+d) :
    |r*x| < 2^28 := by
  rw [abs_mul, abs_of_nonneg nonneg]
  apply lt_of_mul_lt_mul_left _ (show 0 ≤ (10 : ℤ) from by decide)
  by_cases h : r = 0
  · subst r
    norm_num
  nlinarith only [cap, rounded, mul_le_mul_of_nonneg_right root
    (show 0 ≤ 2*r-1 by omega)]

end Akita.GridSweep
