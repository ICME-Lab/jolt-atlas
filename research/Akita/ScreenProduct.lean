import Akita.ProjectedFractions

/-! I0725. A weighted shortlist and both screen statistics use a single
quadratic table. Its linear coefficient may be chosen after the row mix. -/
namespace Akita.ScreenProduct
open Finset Suffix

variable {F I : Type*} [Field F]

/--
id: F5486
from: [I0725, E05209, F2003]
keywords: [tied embedding, exact list, coarse query, mixed moment, residual norm]

The auxiliary PQ enters only in degree one. The coefficient of the
quadratic term binds the norm and the constant then binds the error.
-/
theorem one (y q p s b z : F) :
    (y+z*q)*(p+b*(y-(2*s+z)*q)) =
    p*y+z*(p*q)+b*((y-s*q)^2-(s+z)^2*q^2) := by
  have h := ProjectedFractions.mix y (p+b*(y-2*s*q)) q (-b*q) z
  linear_combination h

/--
id: F5487
from: [I0725, F5486]
keywords: [shortlist, vector product, quadratic fold, varying row step]

The identity holds with an arbitrary step and weight on each row.
A projection onto the tied matrix remains in just the second factor.
-/
theorem row (u : Finset I) (y q p : I → F) (s b z : F) :
    ∑ i ∈ u, (y i+z*q i)*(p i+b*(y i-(2*s+z)*q i)) =
    (∑ i ∈ u, p i*y i)+z*(∑ i ∈ u, p i*q i)+
    b*((∑ i ∈ u, (y i-s*q i)^2)-(s+z)^2*∑ i ∈ u, (q i)^2) := by
  simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun i _ => one ..

/--
id: F5488
from: [I0725, F0534, F2006, F5487]
keywords: [adaptive nuisance coefficient, two fresh scalars, conditional projection error]

Fix the discrepancies in the exact scores, adjusted residuals and
norms before u. An arbitrary choice k u of the discrepancy in degree
one still leaves at most three field units of accepting pairs.
-/
theorem risk [Fintype F] [DecidableEq F] (r e n : F) (bad : r ≠ 0 ∨ e ≠ 0 ∨ n ≠ 0)
    (k : F → F) (a : Finset (F × F))
    (ok : ∀ u z, (u,z) ∈ a → r+u*e+z*k u-z^2*(u*n)=0) :
    bound (Q F) 3 a := by
  let fail := univ.filter fun u => r+u*e=0 ∧ u*n=0
  refine Suffix.join a fail _ 1 2 ?_ ?_
  · suffices fail.card ≤ 1 from Nat.mul_le_mul_right (Q F) this
    refine card_le_one.mpr ?_
    intro u hu v hv
    obtain ⟨h₁,h₂⟩ := (mem_filter.mp hu).2
    obtain ⟨h₃,h₄⟩ := (mem_filter.mp hv).2
    by_contra diff
    have he : e=0 := (mul_eq_zero.mp (show (u-v)*e=0 by linear_combination h₁-h₃)).resolve_left
      (sub_ne_zero.mpr diff)
    have hn : n=0 := (mul_eq_zero.mp (show (u-v)*n=0 by linear_combination h₂-h₄)).resolve_left
      (sub_ne_zero.mpr diff)
    simp [he] at h₁
    simp [he,hn,h₁] at bad
  intro u hu
  by_cases h : r+u*e ≠ 0 ∨ k u ≠ 0
  · refine ProjectedFractions.project (r+u*e,k u,-(u*n)) h _ ?_
    intro z hz
    simp only [ProjectedFractions.form]
    linear_combination ok u z (mem_filter.mp hz).2
  push Not at h
  have nz : u*n ≠ 0 := fun t => hu (mem_filter.mpr ⟨mem_univ _,h.1,t⟩)
  suffices (sectionAt a u).card ≤ 2 from Nat.mul_le_mul_right (Q F) this
  have sole (z : F) (hz : z ∈ sectionAt a u) : z=0 := by
    have w := ok u z (mem_filter.mp hz).2
    simpa [h.1,h.2,nz] using w
  exact (card_le_one.mpr fun z hz y hy => (sole z hz).trans (sole y hy).symm).trans (by decide)

end Akita.ScreenProduct
