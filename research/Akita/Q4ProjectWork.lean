import Akita.Q4Visits
import Mathlib.Data.Real.Basic

/-! I0809. Average the *actual* address bound (160), separately
from the comparison cost. Work in units of 1 / |E|, including
the external terms. The count bound holds on any finite tape. -/
namespace Akita.Q4ProjectWork
open Q4Visits Q4Guarded Finset Suffix
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048

variable {Ω A B : Type} [Fintype Ω]
variable {v : Q4System.Mode} {fee : A → ℕ} {other : B → ℕ}
def tail : ℝ := (denom:ℝ) / ((2^702:ℕ):ℝ)
def costs (s : Finset Ω) (n : ℝ) :=
  (s.card:ℝ)*denom≤n*Fintype.card Ω

/-- Unnormalized form of the first inequality of (160) after
the two-cut deduction and model comparison. External terms e
are also measured in field units. -/
structure Projection (s : Finset Ω) (g : Ω → History v fee) (e : ℝ) where
  skipped : Finset Ω
  small : bound (2^702) 1 skipped
  long : ((s \ skipped).card:ℝ)*denom ≤ ((∑ x, charge (g x) : ℕ):ℝ)+e*Fintype.card Ω

variable {s : Finset Ω} {g : Ω → History v fee} {j : Ω → History v other}
variable {e f : ℝ} {w : ℕ}

/--
id: F6610
from: [I0809, F6605, F6607]
keywords: [discarded branch, additive tail, normalized visits, control event]

No independence is required between the short success event
and the event on which the extraction argument applies.
-/
theorem join (h : Projection s g e) :
    (s.card:ℝ)*denom ≤ ((∑ x, charge (g x) : ℕ):ℝ)+(e+tail)*Fintype.card Ω := by
  have sub : s ⊆ (s \ h.skipped) ∪ h.skipped := by
    intro x hx
    by_cases a : x ∈ h.skipped
    · exact mem_union_right _ a
    · exact mem_union_left _ (mem_sdiff.mpr ⟨hx,a⟩)
  have b : (s.card:ℝ)≤((s \ h.skipped).card:ℝ)+h.skipped.card := by
    exact_mod_cast (card_le_card sub).trans (card_union_le _ _)
  have t : (h.skipped.card:ℝ)*((2^702:ℕ):ℝ)≤Fintype.card Ω := by
    exact_mod_cast (show h.skipped.card*(2^702)≤Fintype.card Ω by
      simpa only [bound,one_mul] using h.small)
  have u : (h.skipped.card:ℝ)*denom≤tail*Fintype.card Ω := by
    rw [tail,div_mul_eq_mul_div,le_div_iff₀ (by positivity),mul_comm _ (denom:ℝ),mul_assoc]
    exact mul_le_mul_of_nonneg_left t (by positivity)
  refine (mul_le_mul_of_nonneg_right b (show 0≤(denom:ℝ) by positivity)).trans ?_
  rw [add_mul,add_mul,← add_assoc]
  exact add_le_add h.long u

/--
id: F6611
from: [I0809, F6608, F6610]
keywords: [one projection, work factor, one final packet, external terms]

All W charged prover visits may belong to this one projection.
-/
theorem single (h : Projection s g e) (visits : ∀ x, (g x).asked.card≤w) :
    costs s (232*(w:ℝ)+e+tail) := by
  have t : (∑ x, charge (g x))≤232*(w*Fintype.card Ω) := by
    refine (aggregate g).trans (Nat.mul_le_mul_left _ ?_)
    simpa only [sum_const,card_univ,smul_eq_mul,mul_comm w] using
      sum_le_sum (s:=univ) (fun i _ => visits i)
  refine (join h).trans ?_
  rw [add_assoc,add_mul (232*(w:ℝ)), mul_assoc 232]
  exact add_le_add (by exact_mod_cast t) le_rfl

/--
id: F6612
from: [I0809, F5842, F6609, F6610]
keywords: [two projections, adaptive split, primary and twin, common statement]

Both inequalities may be applied to the same false paired
report. Sum the inequalities and divide by two. This does not
square an error for an adaptive prover.
-/
theorem pair (a : Projection s g e) (b : Projection s j f)
    (visits : ∀ x, (g x).asked.card+(j x).asked.card≤w) :
    costs s (116*(w:ℝ)+(e+f)/2+tail) := by
  have t : ((∑ x, charge (g x) : ℕ):ℝ)+((∑ x, charge (j x) : ℕ):ℝ) ≤
      2*(116*(w:ℝ)*Fintype.card Ω) := by exact_mod_cast halves g j visits
  unfold costs
  linarith only [join a,join b,t]

end
end Akita.Q4ProjectWork
