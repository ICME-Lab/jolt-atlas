import Akita.ObliquePair
import Akita.ProductGrid

/-! I0530. A finite moment model for selecting a raw head exponent.
None of the moment or phase hypotheses follows from the integer inference rule. -/
namespace Akita.HeadBalance
open Finset ProductGrid
noncomputable section
variable {Ω J : Type} [Fintype Ω] [Fintype J] [DecidableEq J]

/--
id: F3564
from: [I0530, I0412, E03720]
keywords: [isotropic input, second moment, Frobenius norm, channel error]

Evaluate the linear error averaged over a finite isotropic ensemble.
-/
theorem isotropic (p : Ω → ℝ) (x : Ω → J → ℝ) (w : J → ℝ)
    (h : ∀ j k, ∑ o, p o * (x o j * x o k) = if j=k then 1 else 0) :
    ∑ o, p o * (inner w (x o))^2 = energy w := by
  unfold inner energy
  have turn (o) : p o * (∑ j, w j * x o j)^2 =
      ∑ j, ∑ k, p o * (w j * x o j * (w k * x o k)) := by
    rw [sq, sum_mul, mul_sum]
    exact sum_congr rfl fun _ _ => by rw [mul_sum, mul_sum]
  simp_rw [turn]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  have expand (k) : ∑ o, p o * (w j * x o j * (w k * x o k)) =
      w j * w k * (if j=k then 1 else 0) := by
    rw [← h,mul_sum]
    exact sum_congr rfl fun o _ => by ring
  simp_rw [expand]
  simp [sq]

def pair (g h c s a b : ℝ) := (c*g*a-s*h*b)^2 + (s*g*a+c*h*b)^2

/--
id: F3565
from: [I0530, F3564, E03720]
keywords: [phase norm, gain folding, raw head, weight registration]

The phase cancels at constant radius. The phase can depend on the input.
-/
theorem perturb (p : Ω → ℝ) (x : Ω → J → ℝ) (u v : J → ℝ)
    (g h S : ℝ) (c s : Ω → ℝ)
    (cov : ∀ j k, ∑ o, p o * (x o j * x o k) = if j=k then 1 else 0)
    (phase : ∀ o, (c o)^2 + (s o)^2 = 256^2) :
    ∑ o, p o * (pair g h (c o) (s o) (inner u (x o)) (inner v (x o)) / (2^19*S)) =
      (g^2 * energy u + h^2 * energy v) / (8*S) := by
  rw [← isotropic p x u cov,← isotropic p x v cov,mul_sum,mul_sum,
    ← sum_add_distrib,sum_div]
  refine sum_congr rfl fun o _ => ?_
  have eq (a b : ℝ) : pair g h (c o) (s o) a b = 256^2*(g^2*a^2+h^2*b^2) := by
    unfold pair
    rw [← phase o]
    ring
  rw [eq]
  ring

/--
id: F3566
from: [I0530, I0528, E03721]
keywords: [oblique rotation, slope error, conditional moment, covariance, determinant]

Add a pair of centered uncorrelated errors of equal variance through
the scaled adjugate to an arbitrary fixed preceding error.
-/
theorem noise (p r t : Ω → ℝ) (a b V z : ℝ) (pr : ∑ o, p o = 1)
    (hr : ∑ o, p o * r o = 0) (ht : ∑ o, p o * t o = 0)
    (rr : ∑ o, p o * (r o)^2 = V) (tt : ∑ o, p o * (t o)^2 = V)
    (rt : ∑ o, p o * (r o * t o) = 0) :
    ∑ o, p o * ((a+z*(256*r o+11*t o))^2 + (b+z*(9*r o+256*t o))^2) =
      a^2+b^2 + V*z^2*(2*256^2+11^2+9^2) := by
  calc
    _ = (a^2+b^2)*(∑ o, p o)
        + 2*z*(256*a+9*b)*(∑ o, p o * r o)
        + 2*z*(11*a+256*b)*(∑ o, p o * t o)
        + z^2*(256^2+9^2)*(∑ o, p o * (r o)^2)
        + z^2*(11^2+256^2)*(∑ o, p o * (t o)^2)
        + 2*z^2*(256*11+9*256)*(∑ o, p o * (r o * t o)) := by
      simp only [mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [pr,hr,ht,rr,tt,rt]; ring

/--
id: F3567
from: [I0530, F3564, F3566, E03721]
keywords: [weight exponent, slope rounding, isotropic input, second moment, error price]

The raw input multiplier is squared. The two conditional variances
are taken to be the paired raw coordinate energy divided by twelve.
-/
theorem cost (p : Ω → ℝ) (x : Ω → J → ℝ) (u v : J → ℝ) (d z : ℝ)
    (cov : ∀ j k, ∑ o, p o * (x o j * x o k) = if j=k then 1 else 0) :
    ∑ o, p o * ((((d*inner u (x o))^2+(d*inner v (x o))^2)/12)*z^2*
      (2*256^2+11^2+9^2)) =
    d^2*(energy u + energy v)/12*z^2*(2*256^2+11^2+9^2) := by
  rw [← isotropic p x u cov,← isotropic p x v cov,← sum_add_distrib,
    mul_sum,sum_div,sum_mul,sum_mul]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3568
from: [I0530, E03721, E03722]
keywords: [weight registration, monotone tradeoff, slope variance, discrete search]

For any common feasible set the preferred noise term cannot increase
when its price goes up. The weight term cannot decrease.
-/
theorem monotone (a b s t α β : ℝ) (nonneg : 0 ≤ α) (inc : α < β)
    (first : a + α*s ≤ b + α*t) (last : b + β*t ≤ a + β*s) :
    t ≤ s ∧ a ≤ b := by
  have h : t ≤ s := by
    by_contra! lt
    linarith only [first,last,mul_pos (sub_pos.mpr inc) (sub_pos.mpr lt)]
  exact ⟨h,by linarith only [first,mul_le_mul_of_nonneg_left h nonneg]⟩

end
end Akita.HeadBalance
