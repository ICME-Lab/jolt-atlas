import Akita.Q4BlocksPaid

/-! I0815. Integrate the expected debit using the same setup
transfer and events as I0813. Do not replace a pathwise upper
bound on the number of calls by a conditional expectation. -/
namespace Akita.Q4Bundled
open Q4System Q4BlocksPaid Q4Measure Q4Admission Q4ProjectWork Q4Guarded
  Q4Overhead Q4Visits Finset
open scoped Classical
noncomputable section
variable {w n Q : ℕ} {X Y Z : Type} [Fintype Z] {v : Mode}
  {f : X → ℕ} {k : Y → ℕ}
  {g : RealTape w n Z → History v f} {j : RealTape w n Z → History v k}
  {s : Finset (RealTape w n Z)} {e y : ℝ}
  (hw : 128≤w) (hn : n≤Q4SetupPrefix.n)
  (p : Receipt g) (a : Prefix s g e)
include hw hn p a

/--
id: F6793
from: [I0815, F6610, F6725, F6792]
keywords: [actual address sum, author probes, expected budget, no completion charge]

The lookup and range maximum still covers the full address
sum at the new count. Keep the dependent count until averaging.
-/
theorem mean :
    (s.card:ℝ)*denom≤232*(((∑ x, calls p x:ℕ)):ℝ)+
      (factor*e+tail)*Fintype.card (RealTape w n Z) :=
  (Q4ProjectWork.join (project s g e hw hn a)).trans
    (add_le_add (by exact_mod_cast (total p)) le_rfl)

/--
id: F6794
from: [I0815, F6611, F6726, F6793]
keywords: [one projection, bundled work curve, adaptive queries]

One complete vector may be counted as one author call.
All extraction costs remain in the external term.
-/
theorem one (cap : ∀ x, calls p x≤Q) :
    costs s (232*(Q:ℝ)+factor*e+tail) := by
  have t : (∑ x, calls p x)≤Q*Fintype.card (RealTape w n Z) := by
    simpa only [sum_const,card_univ,smul_eq_mul,mul_comm Q] using
      sum_le_sum (s:=univ) (fun i _ => cap i)
  refine (mean hw hn p a).trans ?_
  rw [add_assoc,add_mul (232*(Q:ℝ)),mul_assoc 232]
  exact add_le_add (mul_le_mul_of_nonneg_left (by exact_mod_cast t) (by norm_num)) le_rfl

variable (u : Receipt j) (b : Prefix s j y)
include u b

/--
id: F6795
from: [I0815, F6612, F6727, F6793]
keywords: [common output, interleaved projections, vector work, shared query cap]

The domain split can be chosen adaptively. No maximum
is taken over the split on the successful executions.
-/
theorem two (cap : ∀ x, calls p x+calls u x≤Q) :
    costs s (116*(Q:ℝ)+factor*((e+y)/2)+tail) := by
  have t : (∑ x, calls p x)+(∑ x, calls u x)≤Q*Fintype.card (RealTape w n Z) := by
    rw [← sum_add_distrib]
    simpa only [sum_const,card_univ,smul_eq_mul,mul_comm Q] using
      sum_le_sum (s:=univ) (fun i _ => cap i)
  have r : ((∑ x, calls p x:ℕ):ℝ)+((∑ x, calls u x:ℕ):ℝ)≤
      (Q:ℝ)*Fintype.card (RealTape w n Z) := by exact_mod_cast t
  unfold costs
  linarith only [mean hw hn p a,mean hw hn u b,r]

end
end Akita.Q4Bundled
