import Akita.LiveMoment

/-! I0556. Weight the raw finite history by a geometric progression. -/
namespace Akita.WeightedBand
open Finset BandEnergy
noncomputable section
variable {I : Type*} [Fintype I]

/--
id: F3750
from: [I0556, F3188, E03912]
keywords: [finite window, weighted band, exponential scaling, expiration]

The entering recurrence after multiplication by L to the band index.
Both delays scale by the same factor.
-/
theorem transform (w : ℕ) (L : ℝ) (u : ℕ → ℝ) (n : ℕ) :
    L^(n+1)*past w u (n+1) =
    L/2*(L^n*(u n + past w u n)) -
    (L/2)^(w+1)*lag w (fun j => L^j*(u j+past w u j)) n +
    (L/2)^(w+1)*lag w (fun j => L^j*past w u j) n := by
  have step := advance w n u
  unfold lag at step ⊢
  split
  next h =>
    rw [if_pos h] at step
    have eq : (L/2)^(w+1)*L^(n-w) = L^(n+1)*(1/2:ℝ)^(w+1) := by
      rw [show L/2=L*(1/2) by ring, mul_pow, mul_right_comm, ← pow_add,
        show w+1+(n-w)=n+1 by omega]
    rw [← mul_assoc _ (L^(n-w)) _, eq, ← mul_assoc _ (L^(n-w)) _, eq]
    linear_combination L^(n+1)*step
  next h =>
    rw [if_neg h] at step
    linear_combination L^(n+1)*step

/--
id: F3751
from: [I0556, F3189, F3190, F3191, F3742, E03912]
keywords: [weighted delay, prefix, last state, contraction]

A direct prefix version leaves the final output out of the sum.
-/
theorem prefixBound (w n : ℕ) (x y : ℕ → ℝ) (a c : ℝ) (ha : 0 ≤ a)
    (hc : 0 ≤ c) (h : a+c+c ≤ 1) (init : x 0 = 0)
    (step : ∀ j, x (j+1) = a*y j - c*lag w y j + c*lag w x j) :
    energy (n+1) x ≤ energy n y := by
  have one : energy (n+1) x ≤ a*energy n y + c*energy n (lag w y) + c*energy n (lag w x) := by
    simp only [energy, sum_range_succ' (fun j => (x j)^2) n, init, zero_pow (by decide : 2 ≠ 0),
      add_zero, mul_sum, ← sum_add_distrib]
    apply sum_le_sum
    intro i _
    rw [step]
    exact convex _ _ _ _ _ _ ha hc hc h
  have next : energy n x ≤ energy (n+1) x := by
    unfold energy
    rw [sum_range_succ]
    exact le_add_of_nonneg_right (sq_nonneg _)
  have cost := add_le_add (add_le_add (le_refl (a*energy n y))
    (mul_le_mul_of_nonneg_left (shift w n y) hc))
      (mul_le_mul_of_nonneg_left ((shift w n x).trans next) hc)
  apply le_of_mul_le_mul_left _ (show 0 < 1-c by linarith)
  have pos : 0 ≤ energy n y := sum_nonneg fun _ _ => sq_nonneg _
  linarith only [one.trans cost, mul_le_mul_of_nonneg_right h pos]

/--
id: F3752
from: [I0556, F3750, F3751, E03912]
keywords: [weighted energy, live state, vector, current band, geometric decay]

The physical raw inputs and outputs are weighted only in the proof.
The last band can end at the chosen physical read.
-/
theorem raw (w n : ℕ) (L : ℝ) (u : ℕ → I → ℝ) (z : I → ℝ) (cost budget : ℕ → ℝ)
    (pos : 0 ≤ L) (gap : L/2+(L/2)^(w+1)+(L/2)^(w+1) ≤ 1)
    (done : ∀ j ∈ range n, DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) +
      cost j ≤ DeltaEnergy.sq (fun i => past w (fun e => u e i) j) + budget j)
    (part : DeltaEnergy.sq z + cost n ≤ DeltaEnergy.sq (fun i => past w (fun e => u e i) n) +
      budget n) :
    (L^n)^2 * DeltaEnergy.sq z + ∑ j ∈ range (n+1), (L^j)^2 * cost j ≤
      ∑ j ∈ range (n+1), (L^j)^2 * budget j := by
  have cin :
      ∑ j ∈ range (n+1), (L^j)^2 * DeltaEnergy.sq (fun i => past w (fun e => u e i) j) ≤
      ∑ j ∈ range n, (L^j)^2 * DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) := by
    simp only [DeltaEnergy.sq, mul_sum, ← mul_pow]
    rw [sum_comm, sum_comm (s := range n)]
    apply sum_le_sum
    intro i _
    exact prefixBound w n (fun j => L^j*past w (fun e => u e i) j)
      (fun j => L^j*(u j i+past w (fun e => u e i) j)) (L/2) ((L/2)^(w+1))
      (by positivity) (by positivity) gap (by simp [past,lag]) (transform w L (fun e => u e i))
  have total := sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (done j hj) (sq_nonneg (L^j))
  simp only [mul_add,sum_add_distrib] at total
  have last := mul_le_mul_of_nonneg_left part (sq_nonneg (L^n))
  rw [sum_range_succ] at cin
  rw [sum_range_succ,sum_range_succ]
  linarith only [total, cin, last]

/--
id: F3753
from: [I0556, F3752, E03912]
keywords: [geometric discount, nonnegative charges, causal query, raw energy]

Normalize at the exponent of the read and drop nonnegative spending.
-/
theorem discount (n : ℕ) (X L : ℝ) (cost budget : ℕ → ℝ) (pos : 0 < L)
    (fee : ∀ j ∈ range (n+1), 0 ≤ cost j)
    (h : (L^n)^2 * X + ∑ j ∈ range (n+1), (L^j)^2 * cost j ≤
      ∑ j ∈ range (n+1), (L^j)^2 * budget j) :
    X ≤ ∑ j ∈ range (n+1), (1/L^2)^(n-j) * budget j := by
  have c := sum_nonneg fun j hj => mul_nonneg (sq_nonneg (L^j)) (fee j hj)
  apply le_of_mul_le_mul_left _ (show 0 < (L^n)^2 by positivity)
  refine (le_trans (le_add_of_nonneg_right c) h).trans (le_of_eq ?_)
  rw [mul_sum]
  refine sum_congr rfl fun j hj => ?_
  have e : n = n-j+j := by have := mem_range.mp hj; omega
  rw [← mul_assoc, one_div, inv_pow]
  congr 1
  symm
  rw [mul_inv_eq_iff_eq_mul₀ (by positivity),← pow_mul,← pow_mul,← pow_mul,← pow_add]
  congr 1
  omega

/--
id: F3754
from: [I0556, E03912]
keywords: [clock, W9, short window, mantissa independence, dyadic upper bound]

Two discount choices. An upper power of one half uses integer ceilings.
-/
theorem parameters (w : ℕ) (hw : 1 ≤ w) :
    ((1:ℝ)/2+(1/2)^(w+1)+(1/2)^(w+1) ≤ 1) ∧
    ((3/2:ℝ)/2+((3/2)/2)^10+((3/2)/2)^10 ≤ 1) ∧
    (1/(3/2:ℝ)^2 = 4/9) ∧ (4/9:ℝ) ≤ 1/2 := by
  have e : (1/2:ℝ)^(w+1) ≤ (1/2)^2 := pow_le_pow_of_le_one (by norm_num) (by norm_num) (by omega)
  norm_num
  linarith

end
end Akita.WeightedBand
