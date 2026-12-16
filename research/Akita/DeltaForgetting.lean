import Akita.DeltaLift

/-! I0401. Forget old writes once per exponent class.
Use squared norms in unnormalized clock units. -/
namespace Akita.DeltaForgetting
open Finset Readback DeltaEnergy
noncomputable section
variable {I : Type*} [Fintype I]

/--
id: F2694
from: [I0401, F1114, F2673, E02793]
keywords: [squared triangle inequality, column energy, expiration error]

Two norm allowances combine by ordinary addition. -/
theorem triangle (x y : I → ℝ) (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : DeltaEnergy.sq x ≤ a^2) (hy : DeltaEnergy.sq y ≤ b^2) :
    DeltaEnergy.sq (x-y) ≤ (a+b)^2 := by
  have cs : (dot x y)^2 ≤ (a*b)^2 := by
    rw [mul_pow]
    exact (sum_mul_sq_le_sq_mul_sq univ x y).trans
      (mul_le_mul hx hy (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))
  have expand : DeltaEnergy.sq (x-y) =
      DeltaEnergy.sq x + DeltaEnergy.sq y - 2*dot x y := by
    simp only [DeltaEnergy.sq,Pi.sub_apply,dot,mul_sum,← sum_add_distrib,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have lower : -(a*b) ≤ dot x y := by nlinarith [mul_nonneg ha hb]
  rw [expand]
  nlinarith only [hx,hy,lower]

/--
id: F2695
from: [I0401, F2674, F2676, E02793]
keywords: [nonexpansive update, common forcing, Gated DeltaNet, matched rounding]

A common drive cancels without a bound on its magnitude. -/
theorem common (x y k : I → ℝ) (b f : ℝ) (gate : 0 ≤ b) (key : b*DeltaEnergy.sq k ≤ 1) :
    DeltaEnergy.sq (write x k b f - write y k b f) ≤ DeltaEnergy.sq (x-y) := by
  have diff : write x k b f - write y k b f = write (x-y) k b 0 := by
    have d : dot k (x-y) = dot k x - dot k y := by
      simp only [dot,Pi.sub_apply,mul_sub,sum_sub_distrib]
    funext i
    simp only [Pi.sub_apply,write,d]
    ring
  rw [diff]
  simpa only [add_zero] using budget (x-y) k b 0 0 gate key le_rfl (by simp)

/--
id: F2696
from: [I0401, F2685, F2694, F2695, E02787, E02793]
keywords: [geometric budget, expiration, logarithmic clock, recurrent state]

While the omitted prefix stays unchanged there is no new
error charge. A changed prefix requires a doubled allowance. -/
theorem horizon (x y r k : ℕ → I → ℝ) (a b f : ℕ → ℝ) (T : ℕ)
    (start : x 0 = y 0) (size : ∀ t ≤ T, 0 ≤ a t ∧ DeltaEnergy.sq (r t) ≤ (a t)^2)
    (step : ∀ t < T, 0 ≤ b t ∧ b t*DeltaEnergy.sq (k t) ≤ 1 ∧
      ((r (t+1)=r t ∧ a t ≤ a (t+1)) ∨ 2*a t ≤ a (t+1)) ∧
      x (t+1) = write (x t-(r (t+1)-r t)) (k t) (b t) (f t) ∧
      y (t+1) = write (y t) (k t) (b t) (f t)) :
    DeltaEnergy.sq (x T-y T) ≤ (3*a T)^2 := by
  induction T with
  | zero => simp [start,DeltaEnergy.sq,sq_nonneg]
  | succ t ih =>
    obtain ⟨gate,key,move,hx,hy⟩ := step t (by omega)
    have prev := ih (fun i hi => size i (by omega)) (fun i hi => step i (by omega))
    obtain ⟨h0,r0⟩ := size t (by omega)
    obtain ⟨h1,r1⟩ := size (t+1) le_rfl
    rw [hx,hy]
    apply (common _ _ _ _ _ gate key).trans
    rw [sub_right_comm]
    rcases move with ⟨same,grow⟩ | jump
    · rw [same,sub_self,sub_zero]
      exact prev.trans (by gcongr)
    have bound := triangle _ _ _ _ h1 h0 r1 r0
    apply (triangle _ _ _ _ (by positivity) (add_nonneg h1 h0) prev bound).trans
    gcongr
    linarith

/--
id: F2697
from: [I0401, F2696, E02793]
keywords: [normalized error, moving window, uniform truncation bound]

Normalize one endpoint by the actual positive clock. -/
theorem normalized (x y : I → ℝ) (a p δ : ℝ) (ha : 0 ≤ a) (hp : 0 < p)
    (cap : a ≤ p*δ) (h : DeltaEnergy.sq (x-y) ≤ (3*a)^2) :
    DeltaEnergy.sq (scale p⁻¹ (x-y)) ≤ (3*δ)^2 := by
  have hd : 0 ≤ δ := nonneg_of_mul_nonneg_right (ha.trans cap) hp
  have eq : DeltaEnergy.sq (scale p⁻¹ (x-y)) = (p⁻¹)^2*DeltaEnergy.sq (x-y) := by
    simp only [DeltaEnergy.sq,scale,mul_pow,mul_sum]
  rw [eq]
  apply (mul_le_mul_of_nonneg_left h (sq_nonneg _)).trans
  rw [← mul_pow]
  have g : p⁻¹*(3*a) ≤ 3*δ := by
    rw [inv_mul_le_iff₀ hp]
    linarith only [cap]
  gcongr

end
end Akita.DeltaForgetting
