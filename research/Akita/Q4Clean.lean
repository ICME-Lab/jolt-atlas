import Akita.Q4CleanOutput

/-! I0817. The original suffix extractor is applied with all
application charges still unpaid. Pass the resulting distribution
through two direct retries and then through I0813. -/
namespace Akita.Q4Clean
open Q4Reduced Q4Output Q4Evidence Q4Application Q4System Q4Request Q4Semantics
  Q4CleanOutput Q4KeepPath Q4Guarded Q4Experiment Q4Admission Finset
open scoped Classical
noncomputable section
variable {k w n : ℕ} {r : Request} {m : Network k} {v : Mode} {Z : Type}
  (p : Run w n Z v r m)
abbrev Kernel := ∀ x : RealTape w n Z, Law (Full (p.slot x.1) (p.first x))
variable (μ : Kernel p)
def forget : Q4Reduced.Kernel p := fun x => project _ _ (μ x)
def actual (x : RealTape w n Z) : Part → ℝ
  | .miss => (μ x).pr (missed _ _)
  | .bind => (μ x).pr fun o => (check _ _ o).isSome=true
  | .old => (μ x).pr (remaining _ _)

def weigh (f : RealTape w n Z → ℝ) :=
  liftTrial fun x => if long p x then (denom:ℝ)*f x else 0
def item (j : Part) := weigh p fun x => actual p μ x j

/--
id: F6848
from: [I0817, F6739, F6847]
keywords: [analysis law, true comparison, retained path, setup trial]

The same statements hold on the admitted and short-stopped
experiments, including zero mass on every rejected trial.
-/
theorem entries (t : Trial w n Z) :
    term p (forget p μ) .miss t=item p μ .miss t ∧
    term p (forget p μ) .bind t ≤ item p μ .bind t ∧
    term p (forget p μ) .old t=item p μ .old t := by
  unfold term item weigh liftTrial
  by_cases a : accept w n Z t
  · let x := ((Q4Admission.image w n Z t).mp a).choose
    have h := law _ _ (μ x)
    simp only [dif_pos a,paid,mass,forget,actual]
    generalize hx : (Q4Admission.image w n Z t |>.mp a).choose=x'
    change x=x' at hx
    subst x'
    by_cases b : long p x
    · simp only [if_pos b]
      exact ⟨congrArg _ h.1,mul_le_mul_of_nonneg_left h.2.1 (by positivity),congrArg _ h.2.2⟩
    simp only [if_neg b,le_refl,and_self]
  simp [a]

variable [Fintype Z]

/-- Y indexes original ordinary records across all outer
tables. The suffix miss and comparison bounds are separate
inputs. The equalities specify their tapes and accounting. -/
structure Input (e : ℝ) where
  nn : 0≤e
  Y : Type
  fy : Fintype Y
  suffix : Q4Reference.Law (Trial w n Z) Y
  late : Cut (Trial w n Z) Y
  early : Cut (Trial w n Z) Y
  last : ready suffix late
  first : ready suffix early
  yes : Trial w n Z → ℝ
  price : Trial w n Z → ℝ
  prior : (∑ t, (yes t-suffix.success t))*denom≤∑ t, price t
  sum : ∀ t, price t+((debit late t:ℝ)+debit early t)≤(bill p t:ℝ)
  tape : ∀ t, item p μ .miss t=((yes t-(both suffix late early).success t)+
    Q4DirectCharge.loss (both suffix late early) (bad late early) t)*denom
  compare : (∑ t, item p μ .bind t)≤e*Fintype.card (Trial w n Z)

variable {e : ℝ}

/--
id: F6849
from: [I0817, F6745, F6796, F6797, F6843, F6848]
keywords: [application extension, independent retry, suffix extraction, report guarantee]

The original suffix inequality and the comparison algorithm
with the two matching retries supply the complete application
bounds for I0813 and I0815.
-/
theorem applyRetry (d : Input p μ e) : Paper p (forget p μ) e := by
  letI := d.fy
  refine ⟨d.nn,fun _ => ?_,fun _ => ?_⟩
  · have a := Q4KeepPath.total d.suffix d.late d.early d.last d.first d.yes d.price d.prior
    rw [sum_mul] at a
    rw [Nat.cast_sum]
    apply le_trans _ (a.trans (sum_le_sum fun i _ => d.sum i))
    exact sum_le_sum fun t _ => ((entries p μ t).1.trans (d.tape t)).le
  exact (sum_le_sum fun t _ => (entries p μ t).2.1).trans d.compare

/--
id: F6850
from: [I0817, F6743, F6846, F6848, F6849]
keywords: [unresolved contribution, exact projection, same tape, dictionary]

The remaining probability in field units is the mass of
the full clean-path exception on the original experiment.
-/
theorem residual :
    extra p (forget p μ)=(∑ t, item p μ .old t)/Fintype.card (Trial w n Z) := by
  rw [extra,Q4Reduced.total]
  exact congrArg (· / (Fintype.card (Trial w n Z):ℝ))
    (sum_congr rfl fun t _ => (entries p μ t).2.2)

end
end Akita.Q4Clean
