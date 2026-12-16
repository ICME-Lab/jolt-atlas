import Akita.DeltaAdjoint
import Akita.ScoreBounds
import Mathlib.Data.Real.Basic

/-! I0397. Stability of rank-one writes and coherent scale changes. -/
namespace Akita.DeltaEnergy
open Finset Readback
noncomputable section
variable {I : Type*} [Fintype I]

def sq (x : I → ℝ) := ∑ i, (x i)^2
def write (x k : I → ℝ) (b f : ℝ) := fun i => x i + k i * (f-b*dot k x)
def scale (a : ℝ) (x : I → ℝ) := fun i => a*x i

/--
id: F2673
from: [I0397, F0544, F1114, F2656, E02783]
keywords: [Gated DeltaNet, energy, rank-one correction, quadratic identity]

The write has an exact energy balance, including both
the directional loss and the contraction slack. -/
theorem balance (x k : I → ℝ) (b f : ℝ) :
    b*(sq x-sq (write x k b f))+f^2 =
      b^2*(dot k x)^2 + (1-b*sq k)*(f-b*dot k x)^2 := by
  have expand (c : ℝ) : sq (fun i => x i + k i*c) = sq x + 2*c*dot k x + c^2*sq k := by
    unfold sq dot
    rw [mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  unfold write
  rw [expand]
  ring

/--
id: F2674
from: [I0397, F2673, E02783]
keywords: [feedback, gate, energy allowance, zero gate, Gated DeltaNet]

A nonnegative allowance controls growth for every admissible
write including a zero gate, which forces zero drive. -/
theorem budget (x k : I → ℝ) (b f z : ℝ)
    (gate : 0 ≤ b) (key : b*sq k ≤ 1) (cost : 0 ≤ z) (fee : f^2 ≤ b*z) :
    sq (write x k b f) ≤ sq x + z := by
  rcases gate.eq_or_lt with h | h
  · have hf : f = 0 := by nlinarith [sq_nonneg f]
    have we : write x k b f = x := by funext i; simp [write,hf,← h]
    rw [we]
    exact le_add_of_nonneg_right cost
  have pos : 0 ≤ b*(sq x-sq (write x k b f))+f^2 := by
    rw [balance]
    exact add_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _))
      (mul_nonneg (sub_nonneg.mpr key) (sq_nonneg _))
  apply (mul_le_mul_iff_right₀ h).mp
  linarith only [pos,fee]

/--
id: F2675
from: [I0397, F2674, E02783]
keywords: [accumulated error, decay, stability, finite horizon]

With scalar decays of magnitude at most one, squared costs
can be accumulated across time. -/
theorem horizon (x k : ℕ → I → ℝ) (a b f z : ℕ → ℝ) (T : ℕ)
    (ok : ∀ t < T, |a t| ≤ 1 ∧ 0 ≤ b t ∧ b t * sq (k t) ≤ 1 ∧
      0 ≤ z t ∧ f t ^ 2 ≤ b t * z t ∧
      x (t+1) = write (scale (a t) (x t)) (k t) (b t) (f t)) :
    sq (x T) ≤ sq (x 0) + ∑ t ∈ range T, z t := by
  induction T with
  | zero => simp
  | succ n ih =>
    obtain ⟨ha,hb,hk,hz,hf,step⟩ := ok n (by omega)
    have shrink : sq (scale (a n) (x n)) ≤ sq (x n) := by
      apply sum_le_sum
      intro i _
      unfold scale
      rw [mul_pow]
      exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [abs_le.mp ha])
    rw [step,sum_range_succ,← add_assoc]
    exact (budget _ _ _ _ _ hb hk hz hf).trans
      (add_le_add_left (shrink.trans (ih (fun t ht => ok t (by omega)))) _)

/--
id: F2676
from: [I0397, F2673, F2675, E02783]
keywords: [relative scale, error feedback, perturbed trajectory, Gated DeltaNet]

After adjusting the reference by the cumulative scale ratio,
the tracking error is another write with the same key and gate. -/
theorem track (x y k : I → ℝ) (a d b v e c r : ℝ) (sync : d*c = r*a) :
    write (scale d x) k b (b*v+e) - scale r (write (scale a y) k b (b*v)) =
      write (scale d (x-scale c y)) k b (b*(1-r)*v+e) := by
  have proj : dot k (scale d (x-scale c y)) = dot k (scale d x)-r*dot k (scale a y) := by
    simp only [dot,scale,Pi.sub_apply,mul_sum,← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    linear_combination -(k i*y i)*sync
  funext i
  simp only [Pi.sub_apply,write,proj,scale]
  linear_combination (y i)*sync

omit [Fintype I] in
/--
id: F2677
from: [I0397, F2676, E02783]
keywords: [cumulative decay, rounding, scale precision, block length]

An internal scale with X times the emitted resolution accumulates
at most half a fine unit per step before the last rounding. -/
theorem precision (a p s : ℕ → ℝ) (X r : ℝ) (T : ℕ)
    (pos : 0 < X) (start : s 0 = X*p 0)
    (step : ∀ t < T, |a t| ≤ 1 ∧ p (t+1)=a t*p t ∧ |s (t+1)-a t*s t| ≤ 1/2)
    (grid : |r-s T/X| ≤ 1/2) : |r-p T| ≤ 1/2 + T/(2*X) := by
  have aux (n : ℕ) (hn : n ≤ T) : |s n-X*p n| ≤ (n:ℝ)/2 := by
    induction n with
    | zero => simp [start]
    | succ n ih =>
      obtain ⟨h,e,u⟩ := step n hn
      rw [e,show s (n+1)-X*(a n*p n) = s (n+1)-a n*s n+a n*(s n-X*p n) by ring]
      apply (abs_add_le ..).trans
      rw [abs_mul,Nat.cast_succ]
      linarith only [u,mul_le_of_le_one_left (abs_nonneg (s n-X*p n)) h,ih (by omega)]
  apply (abs_sub_le _ (s T/X) _).trans
  apply add_le_add grid
  rw [div_sub' pos.ne',abs_div,abs_of_pos pos]
  rw [show (T:ℝ)/(2*X) = (T:ℝ)/2/X by ring]
  exact div_le_div_of_nonneg_right (aux T le_rfl) pos.le

end
end Akita.DeltaEnergy
