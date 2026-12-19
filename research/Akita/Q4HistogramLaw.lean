import Akita.Q4VerifierCredit

/-! I0818. Use the exact residual for the original protocol,
or an upper bound on the unfiltered law missing the forecast. -/
namespace Akita.Q4HistogramLaw
open Q4Clean Q4CleanOutput Q4ColumnException Q4Forecast Q4System Q4Request Q4Semantics
  Q4Admission Q4Output Q4Experiment Q4Guarded Q4SoundReport Finset
open scoped Classical
noncomputable section
variable {w n k j : ℕ} {Z : Type} [Fintype Z] {r : Request} {m : Network k}
  (p : Run w n Z .head r m) (μ : Kernel p)
  (d : ∀ s, Q4ColumnException.Format (p.slot s) j)

abbrev Event := ∀ x : RealTape w n Z, Full (p.slot x.1) (p.first x) → Prop
def units (u : Event p) :=
  (∑ t, weigh p (fun x => (μ x).pr (u x)) t)/Fintype.card (Trial w n Z)
def exactEvent : Event p := fun x => joint _ (d x.1) _
def unmarked : Event p := fun x => escape _ (d x.1) _

/--
id: F6868
from: [I0818, F6749, F6847, F6850, F6862]
keywords: [false report, registered model, aggregate gap, exact security term]

The field units of the comparison parameter include the
probability of precisely the intersection of F6861.
-/
theorem same (e : ℝ) :
    rate p (forget p μ) e=e+units p μ (exactEvent p d) := by
  rw [← Q4SoundReport.residual,Q4Clean.residual]
  have h (x : RealTape w n Z) :
      actual p μ x .old=(μ x).pr (exactEvent p d x) := by
    exact (law _ _ (μ x)).2.2.symm.trans (Q4ColumnException.measure _ (d x.1) _ (μ x))
  rw [units]
  unfold item
  simp only [h]

/--
id: F6869
from: [I0818, F6847, F6863, F6868]
keywords: [weighted setup, forecast outside, comparison slope, original full path]

A separate upper bound on the probability of a forecast
miss at a matched wrong target suffices, including in the
averaged two-lane work estimate.
-/
theorem price (e : ℝ) : rate p (forget p μ) e≤e+units p μ (unmarked p d) := by
  rw [same p μ d,units,units]
  apply add_le_add le_rfl
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply sum_le_sum
  intro t _
  unfold weigh liftTrial
  split
  · rename_i a
    dsimp only
    split
    · apply mul_le_mul_of_nonneg_left _ (by positivity)
      let x := (Q4Admission.image w n Z t |>.mp a).choose
      exact (Q4ColumnException.measure _ (d x.1) _ (μ x)).symm.le.trans
        (Q4Forecast.bound _ (d x.1) _ (μ x))
    exact le_rfl
  exact le_rfl

/--
id: F6870
from: [I0818, F6796, F6797, F6849, F6863, F6867, F6869]
keywords: [original protocol, conditional security, complete comparison, zero tail]

With full coverage of the original output law the
numerical parameter for F6796 and F6797 reduces to the
computational comparison allowance alone. This coverage is
a sufficient condition. The general theorem retains the term.
-/
theorem criterion {e : ℝ} (a : Q4Clean.Input p μ e)
    (t : units p μ (unmarked p d)=0) :
    Q4Reduced.Paper p (forget p μ) e ∧ rate p (forget p μ) e≤e :=
  ⟨applyRetry p μ a,(price p μ d e).trans_eq (by rw [t,add_zero])⟩

end
end Akita.Q4HistogramLaw
