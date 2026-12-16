import Akita.RawHead

/-! I0478. Upper bounds from Gram products with controlled rounding. -/
namespace Akita.GramCap
open Finset Readback RawHead
noncomputable section
variable {I J : Type*} [Fintype I] [Fintype J]

def controls (w : J → I → ℝ) (r : ℝ) :=
  ∀ x, DeltaEnergy.sq (proj w x) ≤ DeltaEnergy.sq x * r

/--
id: F3269
from: [I0478, F3250, F3251, E03394, E03395]
keywords: [Gram iteration, adjoint, quadratic form, matrix norm]

A bound on the row Gram form proves the required energy inequality
for the rectangular projection. -/
theorem form (w : J → I → ℝ) (r : ℝ) (hr : 0 ≤ r)
    (h : ∀ y : J → ℝ, (∑ j, ∑ k, y j * (y k * dot (w j) (w k))) ≤
      DeltaEnergy.sq y * r) : controls w r := by
  have expand (x : I → ℝ) (y : J → ℝ) :
      dot x (back w y) = ∑ j, y j * dot x (w j) := by
    simp only [dot,back,mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  intro x
  let y := proj w x
  have dual : DeltaEnergy.sq (back w y) ≤ DeltaEnergy.sq y * r := by
    apply le_trans _ (h y)
    apply le_of_eq
    unfold DeltaEnergy.sq
    simp only [pow_two]
    change dot (back w y) (back w y) = _
    rw [expand]
    apply sum_congr rfl
    intro j _
    rw [show dot (back w y) (w j) = dot (w j) (back w y) from
      sum_congr rfl fun _ _ => mul_comm _ _,expand,mul_sum]
  have e : dot x (back w y) = DeltaEnergy.sq y := by
    rw [expand]
    exact sum_congr rfl fun _ _ => (pow_two _).symm
  have cs : (dot x (back w y))^2 ≤ DeltaEnergy.sq x * DeltaEnergy.sq (back w y) :=
    sum_mul_sq_le_sq_mul_sq univ x (back w y)
  have nn : 0 ≤ DeltaEnergy.sq x := sum_nonneg fun _ _ => sq_nonneg _
  rw [e] at cs
  change DeltaEnergy.sq y ≤ _
  by_contra! fail
  have pos := lt_of_le_of_lt (mul_nonneg nn hr) fail
  nlinarith only [cs.trans (mul_le_mul_of_nonneg_left dual nn),mul_pos pos (sub_pos.mpr fail)]

/--
id: F3270
from: [I0478, F1114, F3250, E03395]
keywords: [rounding error, discarded entries, quadratic form, Gram iteration]

Entrywise error eps costs at most the row count times eps. -/
theorem error (e : J → J → ℝ) (y : J → ℝ) (eps : ℝ) (he : 0 ≤ eps)
    (small : ∀ j k, |e j k| ≤ eps) :
    (∑ j, ∑ k, y j * (y k * e j k)) ≤ DeltaEnergy.sq y * (Fintype.card J * eps) := by
  have cs := sum_mul_sq_le_sq_mul_sq univ (fun _ : J => (1:ℝ)) (fun j => |y j|)
  simp only [one_mul,one_pow,sum_const,nsmul_eq_mul,card_univ,mul_one,sq_abs] at cs
  have l : (∑ j, ∑ k, y j * (y k * e j k)) ≤ (∑ j, |y j|)^2 * eps := by
    rw [pow_two,sum_mul,sum_mul]
    apply sum_le_sum
    intro j _
    rw [mul_sum,sum_mul]
    apply sum_le_sum
    intro k _
    apply (le_abs_self _).trans
    rw [abs_mul,abs_mul,←mul_assoc]
    exact mul_le_mul_of_nonneg_left (small j k) (mul_nonneg (abs_nonneg _) (abs_nonneg _))
  unfold DeltaEnergy.sq
  exact l.trans ((mul_le_mul_of_nonneg_right cs he).trans_eq (by ring))

/--
id: F3271
from: [I0478, F1114, F3251, F3269, F3270, E03394, E03395]
keywords: [Gram iteration, integer rescaling, spectral certificate, operator norm]

If the rounded matrix has operator norm at most u, the original
squared operator norm is at most s·u plus the error allowance. -/
theorem step (w : J → I → ℝ) (a : J → J → ℝ) (s u eps : ℝ)
    (hs : 0 ≤ s) (hu : 0 ≤ u) (he : 0 ≤ eps)
    (rounded : ∀ j k, |dot (w j) (w k)-s*a j k| ≤ eps)
    (child : controls a (u^2)) :
    controls w (s*u+Fintype.card J*eps) := by
  apply form w _ (by positivity)
  intro y
  let e := fun j k => dot (w j) (w k)-s*a j k
  have idn : (∑ j, ∑ k, y j * (y k * dot (w j) (w k))) =
      s * dot y (proj a y) + ∑ j, ∑ k, y j * (y k * e j k) := by
    simp only [proj,dot,mul_sum,←sum_add_distrib,e]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by
      rw [←mul_sum,←mul_sum]
      ring
  have yn : 0 ≤ DeltaEnergy.sq y := sum_nonneg fun _ _ => sq_nonneg _
  have cs : (dot y (proj a y))^2 ≤ DeltaEnergy.sq y * DeltaEnergy.sq (proj a y) :=
    sum_mul_sq_le_sq_mul_sq univ y (proj a y)
  have st := cs.trans (mul_le_mul_of_nonneg_left (child y) yn)
  have b : dot y (proj a y) ≤ DeltaEnergy.sq y*u := by
    nlinarith only [st,mul_nonneg yn hu]
  rw [idn]
  linarith only [error e y eps he rounded,mul_le_mul_of_nonneg_left b hs]

/--
id: F3272
from: [I0478, F2694, F3252, F3271, E03396, E03397]
keywords: [weighted Gram, activation precision, RMSNorm, spectral radius, coordinate error]

The refined bounds work at any nonnegative activation radius.
The second projection pays for the final rounding vector. -/
theorem normalized (w : J → I → ℝ) (g t e : I → ℝ) (u v R B : ℝ)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hr : 0 ≤ R) (hb : 0 ≤ B)
    (ht : DeltaEnergy.sq t ≤ R^2) (he : DeltaEnergy.sq e ≤ B^2)
    (c : controls (fun j i => g i*w j i) (u^2)) (d : controls w (v^2)) :
    DeltaEnergy.sq (proj w (fun i => g i*t i - e i)) ≤ (R*u+B*v)^2 := by
  let b := fun j i => g i*w j i
  have p : DeltaEnergy.sq (proj b t) ≤ (R*u)^2 := by
    rw [mul_pow]
    exact (c t).trans (mul_le_mul_of_nonneg_right ht (sq_nonneg _))
  have f : DeltaEnergy.sq (proj w e) ≤ (B*v)^2 := by
    rw [mul_pow]
    exact (d e).trans (mul_le_mul_of_nonneg_right he (sq_nonneg _))
  have k : proj w (fun i => g i*t i - e i) = proj b t - proj w e := by
    funext j
    simp only [proj,dot,b,Pi.sub_apply,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [k]
  exact DeltaForgetting.triangle _ _ _ _ (by positivity) (by positivity) p f

end
end Akita.GramCap
