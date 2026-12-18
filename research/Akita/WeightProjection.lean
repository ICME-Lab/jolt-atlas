import Akita.SharpProduct

/-! I0711. Fixed-error fractions for arbitrary polynomial weights. -/
namespace Akita.WeightProjection
open MvPolynomial Finset ScoreWeights ScoreLimit
noncomputable section
variable {I F : Type*} [Fintype I] [Field F] {n : ℕ}
variable (a b : I → MvPolynomial (Fin n) F) (m : MvPolynomial (Fin n) F)

def check (u v : I → F) (c : F) (ρ : Fin n → F) :=
  (∑ i, (u i * eval ρ (a i)+v i * eval ρ (b i)))+c*eval ρ m

/--
id: F5263
from: [I0709, I0711, F5201, F5236, E05063]
keywords: [evaluation, two row residuals, single shared value]

For every draw, evaluating the residual polynomial gives the
weighted test, including the term shared by all rows.
-/
theorem evaluate (u v : I → F) (c : F) (ρ : Fin n → F) :
    eval ρ (mix a b m u v c)=check a b m u v c ρ := by
  simp [mix,check,map_sum]

/--
id: F5264
from: [I0711, F2486, F5241, E05063]
keywords: [degree propagation, fixed residuals, score combination]

Multiplying by fixed discrepancies and summing does not increase
the maximum total degree.
-/
theorem budget (d : ℕ) (h : ScoreLimit.degree a b m d) (u v : I → F) (c : F) :
    (mix a b m u v c).totalDegree≤d := by
  have scalar (r : F) (p : MvPolynomial (Fin n) F) (hp : p.totalDegree≤d) :
      (C r*p).totalDegree≤d := (totalDegree_mul _ _).trans (by simpa using hp)
  refine (totalDegree_add _ _).trans (max_le
    (totalDegree_finsetSum_le fun i _ => ?_) (scalar _ _ h.1))
  exact (totalDegree_add _ _).trans (max_le (scalar _ _ (h.2 i).1) (scalar _ _ (h.2 i).2))

/--
id: F5265
from: [I0711, F5202, F5263, E05063]
keywords: [zero error, weighted test, pointwise completeness]

Every draw accepts zero discrepancies.
-/
theorem honest (u v : I → F) (c : F) (ok : MirrorTest.clear u v c) (ρ : Fin n → F) :
    check a b m u v c ρ=0 := by
  obtain ⟨h,rfl⟩ := ok
  simp [check,fun i => (h i).1,fun i => (h i).2]

/--
id: F5266
from: [I0359, I0709, I0711, F2487, F5210, F5238, F5263, F5264, E05072]
keywords: [Schwartz-Zippel, total degree, arbitrary fixed residuals, finite alphabet]

Any separating polynomial test of degree at most d misses a fixed
nonzero vector on at most a d over alphabet size fraction of a nonempty grid.
-/
theorem risk [DecidableEq F] (d : ℕ) (ok : detects a b m) (deg : ScoreLimit.degree a b m d)
    (u v : I → F) (c : F) (bad : ¬MirrorTest.clear u v c) (S : Finset F) :
    #{ρ ∈ Fintype.piFinset (fun _ : Fin n => S) | check a b m u v c ρ=0} /
    (#S^n : ℚ≥0) ≤ (d : ℚ≥0) / #S := by
  have h := schwartz_zippel_totalDegree (mt (ok u v c) bad) S
  simp only [evaluate] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (budget a b m d deg u v c))
    (by positivity))

end
end Akita.WeightProjection
