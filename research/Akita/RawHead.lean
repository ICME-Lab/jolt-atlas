import Akita.HeadBudget
import Akita.PackedDivision

/-! I0474. Certifying energy before folding raw Q/K into a head. -/
namespace Akita.RawHead
open Finset Readback
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]
def proj (w : J → I → ℝ) (x : I → ℝ) (j : J) := dot x (w j)
def cap (w : J → I → ℝ) (r : ℝ) := ∀ j, ∑ k, |dot (w j) (w k)| ≤ r
def back (w : J → I → ℝ) (y : J → ℝ) (i : I) := ∑ j, y j * w j i

/--
id: F3250
from: [I0474, F3120, E03366]
keywords: [Gram matrix, row sum, quadratic form, spectral norm, absolute majorant]

The absolute row sum controls the adjoint for every real vector.
-/
theorem adjoint (w : J → I → ℝ) (y : J → ℝ) (r : ℝ) (h : cap w r) :
    DeltaEnergy.sq (back w y) ≤ DeltaEnergy.sq y * r := by
  let u j k := y j ^ 2 * |dot (w j) (w k)|
  have lim : ∑ j, ∑ k, u j k ≤ DeltaEnergy.sq y * r := by
    simp only [u,DeltaEnergy.sq,sum_mul]
    apply sum_le_sum
    intro j _
    rw [← mul_sum]
    exact mul_le_mul_of_nonneg_left (h j) (sq_nonneg _)
  have expand (x : I → ℝ) : dot x (back w y) = ∑ j, y j * dot x (w j) := by
    simp only [dot,back,mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  have eq : DeltaEnergy.sq (back w y) =
      ∑ j, ∑ k, y j * (y k * dot (w j) (w k)) := by
    change (∑ i, (back w y i)^2) = _
    simp only [pow_two]
    change dot (back w y) (back w y) = _
    rw [expand]
    apply sum_congr rfl
    intro j _
    rw [show dot (back w y) (w j) = dot (w j) (back w y) from
      sum_congr rfl fun _ _ => mul_comm _ _,expand,mul_sum]
  have upper : 2 * DeltaEnergy.sq (back w y) ≤ ∑ j, ∑ k, (u j k + u k j) := by
    rw [eq]
    simp only [mul_sum]
    apply sum_le_sum
    intro j _
    apply sum_le_sum
    intro k _
    unfold u
    rw [show dot (w k) (w j) = dot (w j) (w k) from
      sum_congr rfl fun _ _ => mul_comm _ _]
    apply (le_abs_self _).trans
    simp only [abs_mul,abs_of_pos (by norm_num : (0:ℝ)<2)]
    have s := mul_nonneg (sq_nonneg (|y j|-|y k|)) (abs_nonneg (dot (w j) (w k)))
    rw [sub_sq,sq_abs,sq_abs] at s
    linarith
  simp only [sum_add_distrib] at upper
  have swap : ∑ j, ∑ k, u k j = ∑ j, ∑ k, u j k := sum_comm
  rw [swap] at upper
  linarith

/--
id: F3251
from: [I0474, F1114, F3121, F3250, E03366]
keywords: [QK projection, squared norm, authenticated energy, matrix certificate]

A registered row cap and one input energy suffice for every head.
-/
theorem forward (w : J → I → ℝ) (x : I → ℝ) (r : ℝ) (hr : 0 ≤ r) (h : cap w r) :
    DeltaEnergy.sq (proj w x) ≤ DeltaEnergy.sq x * r := by
  let y := proj w x
  have e : DeltaEnergy.sq y = dot x (back w y) := by
    unfold DeltaEnergy.sq
    simp only [dot,back,mul_sum]
    rw [sum_comm (f:=fun i j => x i * (y j * w j i))]
    apply sum_congr rfl
    intro j _
    rw [pow_two]
    change y j * dot x (w j) = _
    rw [dot,mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have nx : 0 ≤ DeltaEnergy.sq x := sum_nonneg fun _ _ => sq_nonneg _
  have cs : (DeltaEnergy.sq y)^2 ≤ DeltaEnergy.sq x * (DeltaEnergy.sq y * r) := by
    have a : (dot x (back w y))^2 ≤ DeltaEnergy.sq x * DeltaEnergy.sq (back w y) :=
      sum_mul_sq_le_sq_mul_sq univ x (back w y)
    rw [← e] at a
    exact a.trans (mul_le_mul_of_nonneg_left (adjoint _ _ _ h) nx)
  change DeltaEnergy.sq y ≤ _
  by_contra! fail
  have pos := lt_of_le_of_lt (mul_nonneg nx hr) fail
  nlinarith only [cs,mul_pos pos (sub_pos.mpr fail)]

/--
id: F3252
from: [I0474, F2694, F2884, F3251, E03366]
keywords: [RMSNorm, gain scaling, rounding error, uniform bound, QK projection]

A gain-weighted cap handles the ideal vector. Only the small rounding
error requires an unweighted estimate.
-/
theorem uniform (w : J → I → ℝ) (g t e : I → ℝ) (u v : ℝ)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (ht : DeltaEnergy.sq t ≤ 32^2)
    (he : DeltaEnergy.sq e ≤ 64^2) (c : cap (fun j i => g i*w j i) (u^2))
    (d : cap w (v^2)) :
    DeltaEnergy.sq (proj w (fun i => g i*t i - e i)) ≤ (32*u + 64*v)^2 := by
  let b := fun j i => g i*w j i
  have a : DeltaEnergy.sq (proj b t) ≤ (32*u)^2 := by
    rw [mul_pow]
    exact (forward b t _ (sq_nonneg _) c).trans (mul_le_mul_of_nonneg_right ht (sq_nonneg _))
  have f : DeltaEnergy.sq (proj w e) ≤ (64*v)^2 := by
    rw [mul_pow]
    exact (forward w e _ (sq_nonneg _) d).trans (mul_le_mul_of_nonneg_right he (sq_nonneg _))
  have k : proj w (fun i => g i*t i - e i) = proj b t - proj w e := by
    funext j
    simp only [proj,dot,b,Pi.sub_apply,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [k]
  exact DeltaForgetting.triangle _ _ _ _ (by positivity) (by positivity) a f

/--
id: F3253
from: [I0474, F3251, F3252, E03365]
keywords: [canonical energy, prime field, integer lift, public scalar]

Once the actual sum of squares is below the characteristic, its field
claim determines the full natural number, without a signed half bound.
-/
theorem recover {p s : ℕ} (v : ZMod p) (hs : s < p) (eq : v = (s : ZMod p)) :
    v.val = s := by
  rw [eq, ZMod.val_natCast_of_lt hs]

end
end Akita.RawHead
