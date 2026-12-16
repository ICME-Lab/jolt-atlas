import Akita.DeltaEnergy

/-! I0467. An energy estimate for finite histories on an exponent grid.
No probability model or separation of observations within a band. -/
namespace Akita.BandEnergy
open Finset DeltaEnergy Readback
noncomputable section
variable {I : Type*} [Fintype I]

def lag (d : ℕ) (u : ℕ → ℝ) (n : ℕ) := if d ≤ n then u (n-d) else 0
def past (w : ℕ) (u : ℕ → ℝ) (n : ℕ) :=
  ∑ d ∈ range w, (1/2:ℝ)^(d+1) * lag (d+1) u n
def energy (n : ℕ) (u : ℕ → ℝ) := ∑ j ∈ range n, (u j)^2

/--
id: F3188
from: [I0467, E03317]
keywords: [exponent window, expiration, geometric series, causal prefix]

Moving a geometric window one step adds the current band and removes precisely
the oldest contribution, including at the initial incomplete windows.
-/
theorem advance (w n : ℕ) (u : ℕ → ℝ) :
    past w u (n+1) + (1/2:ℝ)^(w+1) * lag w u n = (u n + past w u n)/2 := by
  have h := sum_range_succ' (fun d => (1/2:ℝ)^(d+1) * lag d u n) w
  rw [sum_range_succ] at h
  have he (d : ℕ) : lag (d+1) u (n+1) = lag d u n := by simp [lag]
  unfold past
  simp only [he]
  rw [h, show lag 0 u n = u n by simp [lag]]
  simp only [pow_succ _ (_+1), mul_right_comm _ (1/2:ℝ) (lag _ _ _), ← sum_mul]
  ring

/--
id: F3189
from: [I0467, E03317]
keywords: [finite horizon, delay, energy, zero padding]

Shifting a finite sequence right with zero fill cannot raise its squared energy.
-/
theorem shift (w n : ℕ) (u : ℕ → ℝ) : energy n (lag w u) ≤ energy n u := by
  induction w generalizing n with
  | zero => simp [energy, lag]
  | succ w ih =>
    cases n with
    | zero => simp [energy]
    | succ n =>
      have he (d : ℕ) : lag (w+1) u (d+1) = lag w u d := by simp [lag]
      unfold energy
      rw [sum_range_succ', sum_range_succ (fun j => (u j)^2)]
      simp only [he, show lag (w+1) u 0 = 0 by simp [lag], zero_pow (by decide : 2 ≠ 0), add_zero]
      exact (ih n).trans (le_add_of_nonneg_right (sq_nonneg _))

/--
id: F3190
from: [I0467, E03317]
keywords: [Jensen inequality, signed recurrence, energy estimate]

Three signed terms with nonnegative coefficient magnitudes of sum at most one
have squared sum bounded by the corresponding weighted sum of squares.
-/
theorem convex (a b c x y z : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (h : a+b+c ≤ 1) : (a*x-b*y+c*z)^2 ≤ a*x^2+b*y^2+c*z^2 := by
  have rem : 0 ≤ 1-(a+b+c) := sub_nonneg.mpr h
  rw [← sub_nonneg, show a*x^2+b*y^2+c*z^2-(a*x-b*y+c*z)^2 =
      (1-(a+b+c))*(a*x^2+b*y^2+c*z^2)+a*b*(x+y)^2+a*c*(x-z)^2+b*c*(y+z)^2 by ring]
  positivity

/--
id: F3191
from: [I0467, F3189, F3190]
keywords: [delay recurrence, finite horizon, dissipativity, signed feedback]

A nonnegative contraction on three coefficient magnitudes bounds all the
incoming energies by the outgoing energies on the very same prefix.
-/
theorem dissipate (w n : ℕ) (x y : ℕ → ℝ) (a b c : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hc : 0 ≤ c) (small : c < 1) (h : a+b+c ≤ 1) (init : x 0 = 0)
    (step : ∀ j, x (j+1) = a*y j - b*lag w y j + c*lag w x j) :
    energy n x ≤ energy n y := by
  have first : energy n x ≤ ∑ j ∈ range n, (x (j+1))^2 := by
    have e := sum_range_succ' (fun j => (x j)^2) n
    rw [sum_range_succ, init] at e
    unfold energy
    linarith [sq_nonneg (x n)]
  have one : energy n x ≤ a*energy n y + b*energy n (lag w y) + c*energy n (lag w x) := by
    refine first.trans ?_
    simp only [energy, mul_sum, ← sum_add_distrib]
    apply sum_le_sum
    intro i _
    rw [step]
    exact convex _ _ _ _ _ _ ha hb hc h
  have cost := add_le_add (add_le_add (le_refl (a*energy n y))
    (mul_le_mul_of_nonneg_left (shift w n y) hb)) (mul_le_mul_of_nonneg_left (shift w n x) hc)
  apply le_of_mul_le_mul_left _ (sub_pos.mpr small)
  have pos : 0 ≤ energy n y := sum_nonneg fun _ _ => sq_nonneg _
  linarith only [one.trans cost, mul_le_mul_of_nonneg_right h pos]

/--
id: F3192
from: [I0467, F3188, F3191]
keywords: [hard window, band energy, expiration, Gated DeltaNet, mantissa gap]

For arbitrary writes at the scale of the end of each band, the entering state
at the lowest mantissa is a contraction of the sequence of band outputs.
-/
theorem history (w n : ℕ) (r : ℝ) (u : ℕ → ℝ) (hr : 0 ≤ r)
    (gap : r/2+r*(1/2)^(w+1)+(1/2)^(w+1) ≤ 1) :
    energy n (fun j => r * past w u j) ≤ energy n (fun j => u j + past w u j) := by
  refine dissipate w n _ _ (r/2) (r*(1/2)^(w+1)) ((1/2)^(w+1))
    (by positivity) (by positivity) (by positivity) ?_ gap ?_ ?_
  · exact pow_lt_one₀ (by norm_num) (by norm_num) (by omega)
  · simp [past, lag]
  · intro j
    have hd : lag w (fun t => u t + past w u t) j =
        lag w u j + lag w (past w u) j := by simp [lag]; split <;> simp
    have hm : lag w (fun t => r * past w u t) j =
        r * lag w (past w u) j := by simp [lag]
    rw [hd, hm]
    linear_combination r * advance w j u

/--
id: F3193
from: [I0467, F3192]
keywords: [energy telescoping, Gated DeltaNet, vector recurrence, finite clock]

Sum arbitrary within-band spending inequalities over all bands. The state
energies cancel even with abrupt expiration of old writes.
-/
theorem bands (w n : ℕ) (r : ℝ) (u : ℕ → I → ℝ) (cost budget : ℕ → ℝ)
    (hr : 0 ≤ r) (gap : r/2+r*(1/2)^(w+1)+(1/2)^(w+1) ≤ 1)
    (localstep : ∀ j ∈ range n,
      DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) + cost j ≤
      DeltaEnergy.sq (fun i => r * past w (fun e => u e i) j) + budget j) :
    ∑ j ∈ range n, cost j ≤ ∑ j ∈ range n, budget j := by
  have total := sum_le_sum localstep
  rw [sum_add_distrib, sum_add_distrib] at total
  have contraction :
      ∑ j ∈ range n, DeltaEnergy.sq (fun i => r * past w (fun e => u e i) j) ≤
      ∑ j ∈ range n, DeltaEnergy.sq (fun i => u j i + past w (fun e => u e i) j) := by
    unfold DeltaEnergy.sq
    rw [sum_comm, sum_comm (s := range n)]
    exact sum_le_sum fun i _ => history w n r (fun e => u e i) hr gap
  exact le_of_add_le_add_left (total.trans (add_le_add_left contraction _))

/--
id: F3194
from: [I0467, F2673, E03312]
keywords: [Gated DeltaNet, write gate, innovation, energy balance]

Charge half the squared innovation times the gate against twice the drive
energy times the gate. The drive may include the realized rounding error.
-/
theorem innovation (x k : I → ℝ) (b v : ℝ) (hb : 0 ≤ b) (norm : b * DeltaEnergy.sq k ≤ 1) :
    DeltaEnergy.sq (write x k b (b*v)) + b * (v-dot k x)^2 / 2 ≤
    DeltaEnergy.sq x + 2*b*v^2 := by
  rcases hb.eq_or_lt with eq | pos
  · rw [← eq]
    have hw : DeltaEnergy.write x k 0 0 = x := by funext i; simp [DeltaEnergy.write]
    simp [hw]
  apply le_of_mul_le_mul_left _ pos
  have spare : 0 ≤ (1-b*DeltaEnergy.sq k) * (b*v-b*dot k x)^2 :=
    mul_nonneg (sub_nonneg.mpr norm) (sq_nonneg _)
  linarith only [balance x k b (b*v), spare, sq_nonneg (b*(v+dot k x))]

/--
id: F3195
from: [I0467, E03316]
keywords: [integer mantissa, exponent grid, W9, window length, sufficient condition]

The ratio 510/256 satisfies the finite energy condition at width nine.
The ratio 511/256 violates that sufficient condition.
-/
theorem cut :
    (510/256:ℝ)/2+(510/256)*(1/2)^10+(1/2)^10 ≤ 1 ∧
    1 < (511/256:ℝ)/2+(511/256)*(1/2)^10+(1/2)^10 := by norm_num

end
end Akita.BandEnergy
