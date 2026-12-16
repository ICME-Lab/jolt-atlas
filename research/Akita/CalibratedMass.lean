import Akita.MassPrices

/-! I0411. A diagonally priced move for a full calibration matrix. -/
namespace Akita.CalibratedMass
open Akita.GreedyRadius Akita.MassPrices Finset
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

def diag (G : J → J → ℝ) (i : J) := ∑ j, |G i j|
def form (G : J → J → ℝ) (v : J → ℝ) := ∑ i, ∑ j, G i j * v i * v j
def gram (X : I → J → ℝ) (i j : J) := ∑ t, X t i * X t j
def slope (X : I → J → ℝ) (r : I → ℝ) (i : J) := ∑ t, X t i * r t
def code (a b c : J → ℤ) (j : J) := (val (a j) (b j) (c j):ℝ)

/--
id: F2735
from: [I0411, E02822, E02837]
keywords: [diagonal majorizer, symmetric quadratic form, calibration, row sum]

Absolute row sums give a positive semidefinite upper bound for
every real symmetric matrix, including singular ones. -/
theorem major (G : J → J → ℝ) (sym : ∀ i j, G i j = G j i) (v : J → ℝ) :
    form G v ≤ ∑ i, diag G i * (v i)^2 := by
  have term (a x y : ℝ) : 2*(a*x*y) ≤ |a| * x^2 + |a| * y^2 := by
    rcases le_total 0 a with h | h
    · rw [abs_of_nonneg h]
      nlinarith [mul_nonneg h (sq_nonneg (x-y))]
    · rw [abs_of_nonpos h]
      nlinarith [mul_nonneg (neg_nonneg.mpr h) (sq_nonneg (x+y))]
  have h : 2 * form G v ≤
      ∑ i, ∑ j, (|G i j| * (v i)^2 + |G i j| * (v j)^2) := by
    simp only [form,mul_sum]
    exact sum_le_sum fun i _ => sum_le_sum fun j _ => term _ _ _
  have same : (∑ i, ∑ j, |G i j| * (v j)^2) = ∑ i, ∑ j, |G i j| * (v i)^2 := by
    rw [sum_comm]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    rw [sym j i]
  simp only [sum_add_distrib] at h
  rw [same] at h
  simp only [diag,sum_mul]
  linarith

/--
id: F2736
from: [I0411, E02822, E02837]
keywords: [least squares, Gram matrix, exact projection change, residual]

Expand a block move while retaining all contributions outside the
block in the residual r. -/
theorem changeLoss (X : I → J → ℝ) (r : I → ℝ) (v : J → ℝ) :
    (∑ t, (r t + ∑ i, X t i * v i)^2) - (∑ t, (r t)^2) =
      2 * (∑ i, slope X r i * v i) + form (gram X) v := by
  have lin : (∑ i, slope X r i * v i) = ∑ t, r t * ∑ i, X t i * v i := by
    simp only [slope,sum_mul,mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have quad : form (gram X) v = ∑ t, (∑ i, X t i * v i)^2 := by
    simp only [form,gram,sum_mul,pow_two,mul_sum]
    conv_rhs => rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring
  rw [lin,quad,mul_sum,← sum_add_distrib,← sum_sub_distrib]
  exact sum_congr rfl fun t _ => by ring

/--
id: F2737
from: [I0411, F2735, F2736, E02822, E02837]
keywords: [quadratic surrogate, calibration error, correlated inputs, safe rounding]

Any improvement in the shifted separable surrogate is a lower bound
on the improvement of the exact calibration loss. -/
theorem descent (X : I → J → ℝ) (r : I → ℝ) (p t z : J → ℝ)
    (touch : ∀ i, diag (gram X) i * (p i - t i) = slope X r i) :
    (∑ s, (r s + ∑ i, X s i * (z i - p i))^2) - (∑ s, (r s)^2) ≤
      (∑ i, diag (gram X) i * (t i - z i)^2) - (∑ i, diag (gram X) i * (t i - p i)^2) := by
  have sym (i j : J) : gram X i j = gram X j i :=
    sum_congr rfl fun _ _ => mul_comm _ _
  rw [changeLoss X r (fun i => z i - p i)]
  refine (add_le_add_right (major (gram X) sym _) _).trans ?_
  rw [mul_sum,← sum_add_distrib,← sum_sub_distrib]
  refine sum_le_sum fun i _ => ?_
  rw [← touch]
  exact le_of_eq (by ring)

/--
id: F2738
from: [I0411, F2737, F2730, E02837]
keywords: [price certificate, calibration step, feasible code, signed budget]

The common-price tests at the shifted targets certify both
attainment of the requested surrogate and calibration descent. -/
theorem update (X : I → J → ℝ) (r : I → ℝ) (a b c : J → ℤ)
    (t : J → ℝ) (C : ℕ) (n : J → ℕ) (price : ℝ) (old : cost a b c ≤ C)
    (touch : ∀ i, diag (gram X) i * (code a b c i - t i) = slope X r i)
    (hp : 0 ≤ price) (ok : ∑ i, n i ≤ C) (tight : price = 0 ∨ ∑ i, n i = C)
    (right : ∀ i, diag (gram X) i * gain (t i) (n i) ≤ price)
    (left : ∀ i, 0 < n i → price ≤ diag (gram X) i * gain (t i) (n i-1)) :
    ∃ d e f, cost d e f ≤ C ∧
      loss t (diag (gram X)) d e f = ∑ i, diag (gram X) i * rem (t i) (n i)^2 ∧
      (∑ s, (r s + ∑ i, X s i * (code d e f i - code a b c i))^2) ≤ ∑ s, (r s)^2 := by
  obtain ⟨d,e,f,new,h,win⟩ := block t (diag (gram X))
    (fun _ => sum_nonneg (fun _ _ => abs_nonneg _)) C n price hp ok tight right left
  refine ⟨d,e,f,new,h,sub_nonpos.mp ?_⟩
  exact (descent X r (code a b c) t (code d e f) touch).trans (sub_nonpos.mpr (win a b c old))

end
end Akita.CalibratedMass
