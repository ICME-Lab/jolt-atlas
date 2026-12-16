import Akita.CalibratedMass

/-! I0459. Separate isolated unit error from the displacement
of the whole output. A common predictor may be fitted directly
in output coordinates. -/
namespace Akita.ChannelGram
open Finset CalibratedMass
noncomputable section
variable {I J K L : Type} [Fintype I] [Fintype J] [Fintype K]

def project (E : I → J → ℝ) (w : J → ℝ) (t : I) := ∑ j, E t j*w j

/--
id: F3143
from: [I0459, F2736, E03253]
keywords: [projected error, Gram matrix, calibration, activation error]

Use the earlier quadratic move with a zero original residual. -/
theorem power (E : I → J → ℝ) (w : J → ℝ) :
    (∑ t, (project E w t)^2) = form (gram E) w := by
  simpa [project,CalibratedMass.slope] using changeLoss E (fun _ => 0) w

/--
id: F3144
from: [I0459, F2795, F3094, F3143, E03253]
keywords: [channel error, paired Gram, Down projection, off diagonal interaction]

Products of off-diagonal entries measure the terms missed when
summing the squared unit errors separately. -/
theorem joint (E : I → J → ℝ) (D : K → J → ℝ) :
    (∑ k, ∑ t, (project E (D k) t)^2) =
    ∑ i, ∑ j, gram E i j * gram D i j := by
  simp_rw [power]
  unfold form
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  simp only [gram,mul_sum,mul_assoc]

/--
id: F3145
from: [I0459, F3093, F3144, E03253]
keywords: [compensation, output mean, squared error, variance]

A supplied target average splits out its exact coherent part. -/
theorem mean (z : I → ℝ) (m : ℝ)
    (h : (∑ i, z i) = Fintype.card I*m) :
    (∑ i, z i^2) = (∑ i, (z i-m)^2)+Fintype.card I*m^2 := by
  have e (i : I) : (z i-m)^2 = (z i)^2-2*m*z i+m^2 := by ring
  simp_rw [e]
  rw [sum_add_distrib,sum_sub_distrib,←mul_sum,h,sum_const,card_univ,nsmul_eq_mul]
  ring

/--
id: F3146
from: [I0459, F2736, E03250, E03254]
keywords: [ridge regression, correction, normal equations, output transfer]

A solution of the per-unit normal equations also satisfies them
after any fixed output map, even a rank-deficient map. -/
theorem transfer (X : I → L → ℝ) (E : I → J → ℝ) (B : L → J → ℝ) (d : J → ℝ)
    (lam : ℝ) (h : ∀ j l, CalibratedMass.slope X (fun t => E t j) l+lam*B l j=0) (l : L) :
    CalibratedMass.slope X (project E d) l+lam*project B d l=0 := by
  have e : CalibratedMass.slope X (project E d) l = ∑ j, CalibratedMass.slope X (fun t => E t j) l*d j := by
    simp only [CalibratedMass.slope,project,sum_mul,mul_sum,mul_assoc]
    rw [sum_comm]
  rw [e,project,mul_sum,←sum_add_distrib]
  apply sum_eq_zero
  intro j _
  rw [←mul_assoc lam,←add_mul,h,zero_mul]

/--
id: F3147
from: [I0459, F2736, F3143, F3146, E03254]
keywords: [excess risk, ridge regularization, snapping, integer Down]

Given a fitted residual r and solution p, changing the solution by
v adds this exact nonnegative cost when the ridge weight is nonnegative. -/
theorem difference [Fintype L] (X : I → L → ℝ) (r : I → ℝ) (p v : L → ℝ) (lam : ℝ)
    (h : ∀ l, CalibratedMass.slope X r l+lam*p l=0) :
    ((∑ t, (r t+project X v t)^2)+lam*∑ l, (p l+v l)^2) -
      ((∑ t, r t^2)+lam*∑ l, p l^2) =
    (∑ t, (project X v t)^2)+lam*∑ l, v l^2 := by
  have e : (∑ t, (r t+project X v t)^2)-(∑ t, r t^2) =
      2*(∑ l, CalibratedMass.slope X r l*v l)+form (gram X) v := changeLoss X r v
  have u : 2*(∑ l, CalibratedMass.slope X r l*v l)+lam*(∑ l, (p l+v l)^2)-lam*∑ l, p l^2 =
      lam*∑ l, v l^2 := by
    simp only [mul_sum,←sum_add_distrib,←sum_sub_distrib]
    apply sum_congr rfl
    intro l _
    linear_combination 2*v l * h l
  rw [power]
  linarith only [e,u]

/--
id: F3148
from: [I0459, F2736, F3146, F3147, E03254]
keywords: [integer correction, ridge optimum, shared predictor, Down weights]

Every output direction is optimal against arbitrary downstream
corrections in these features. No inverse Down matrix is needed. -/
theorem optimum [Fintype L] (X : I → L → ℝ) (E : I → J → ℝ) (B : L → J → ℝ)
    (d : J → ℝ) (v : L → ℝ) (lam : ℝ) (hl : 0 ≤ lam)
    (h : ∀ j l, CalibratedMass.slope X (fun t => E t j) l+lam*B l j=0) :
    (∑ t, (project E d t)^2)+lam*(∑ l, (project B d l)^2) ≤
    (∑ t, (project E d t+project X v t)^2)+lam*(∑ l, (project B d l+v l)^2) := by
  apply sub_nonneg.mp
  rw [difference _ _ _ _ _ (transfer X E B d lam h)]
  exact add_nonneg (sum_nonneg fun _ _ => sq_nonneg _)
    (mul_nonneg hl (sum_nonneg fun _ _ => sq_nonneg _))

/--
id: F3149
from: [I0459, F3094, F3144, E03249, E03253]
keywords: [counterexample, cancellation, ranking reversal, two units]

Both isolated residuals may become smaller and the projected
error larger, even with a fixed positive Down vector. -/
theorem reversal :
    (1:ℝ)^2 < 2^2 ∧ (1:ℝ)^2 < (-2)^2 ∧ ((1:ℝ)+1)^2 > (2+(-2))^2 := by
  norm_num

end
end Akita.ChannelGram
