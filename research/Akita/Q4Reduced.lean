import Akita.Q4Experiment

/-! I0813. Apply the two inequalities to the same law, with
the same attached model comparison. The miss term does not
know whether the report is true or false. -/
namespace Akita.Q4Reduced
open Q4Evidence Q4Output Q4Experiment Q4System Q4Request Q4Semantics
  Q4Measure Q4Visits Q4Admission Q4Guarded Finset
open scoped Classical
noncomputable section

variable {k w n : ℕ} {r : Request} {m : Network k} {v : Mode} {Z : Type}
  (p : Run w n Z v r m)
abbrev Kernel := ∀ x : RealTape w n Z, Law (Out (p.slot x.1) (p.first x))
variable (μ : Kernel p)

inductive Part
  | miss
  | bind
  | old

def mass (x : RealTape w n Z) : Part → ℝ
  | .miss => missing _ _ (μ x)
  | .bind => found _ _ (μ x)
  | .old => unclear _ _ (μ x)
def paid (j : Part) (x : RealTape w n Z) : ℝ :=
  if long p x then (denom:ℝ)*mass p μ x j else 0
def term (j : Part) := liftTrial (paid p μ j)
def bill := liftTrial (fun x => charge (p.g x))

/--
id: F6742
from: [I0813, F6738, F6739]
keywords: [weighted probability, rejected trial, accepted event]

A rejected or replaced submission gives no error term.
-/
theorem pos (j : Part) (y : Trial w n Z) : 0≤term p μ j y := by
  unfold term liftTrial
  split
  · unfold paid
    split
    · apply mul_nonneg (by positivity)
      have h (x : RealTape w n Z) := positive _ _ (μ x)
      cases j
      · exact (h _).1
      · exact (h _).2.1
      exact (h _).2.2
    exact le_rfl
  exact le_rfl

variable [Fintype Z]
def total (j : Part) := ∑ y, term p μ j y
def extra := total p μ .old/Fintype.card (Trial w n Z)

/-- The paper's inputs in units of 1/q. The first inequality is
(160) with the address-by-address upper prices. The second
is the comparison bound of Lemma 10.20. -/
structure Paper (e : ℝ) : Prop where
  nn : 0≤e
  extraction : (∀ s, Conditions (p.slot s)) →
    total p μ .miss≤((∑ y, bill p y : ℕ):ℝ)
  comparison : (∀ s, Conditions (p.slot s)) →
    total p μ .bind≤e*Fintype.card (Trial w n Z)

/--
id: F6743
from: [I0813, F6737, F6742]
keywords: [residual term, revised mode, projection, original dictionary]

The residual probability is defined on the same extractor
law as the comparison probability.
-/
theorem revised (h : v=.revised) : extra p μ=0 := by
  have a (y) : term p μ .old y=0 := by
    simp only [term,liftTrial,paid,mass,Q4Output.zero _ _ _ h,mul_zero,
      ite_self,dite_eq_ite]
  simp only [extra,total,a,sum_const_zero,zero_div]

variable {s : Finset (RealTape w n Z)} (bad : falseAt p s)
include bad

/--
id: F6744
from: [I0813, F6736, F6739, F6741, F6742]
keywords: [false report, joint experiment, union bound, per-tape extraction]

The false-report event enters the argument here. Neither
input inequality of Paper has that event as its left side.
-/
theorem count :
    (((kept s (skipped p)).map (link w n Z)).card:ℝ)*denom≤
      total p μ .miss+(total p μ .bind+total p μ .old) := by
  let a := (kept s (skipped p)).map (link w n Z)
  let j (y) := term p μ .miss y+(term p μ .bind y+term p μ .old y)
  have h : (∑ _ ∈ a, (denom:ℝ))≤∑ y ∈ a, j y := by
    apply sum_le_sum
    intro y hy
    obtain ⟨x,hx,rfl⟩ := mem_map.mp hy
    have u := retain p bad hx
    simp only [j,term,linked,paid,if_pos u.1,mass,← mul_add]
    exact le_mul_of_one_le_right (by positivity) (cover _ _ (μ x) u.2)
  have t := h.trans (sum_le_sum_of_subset_of_nonneg (subset_univ a)
    (fun i _ _ => add_nonneg (pos p μ _ i) (add_nonneg (pos p μ _ i) (pos p μ _ i))))
  simpa only [a,sum_const,nsmul_eq_mul,j,sum_add_distrib,total] using t

variable [Nonempty Z] {e : ℝ} (h : Paper p μ e)
include h

/--
id: F6745
from: [I0813, F6734, F6740, F6742, F6744]
keywords: [Akita extraction, registered comparison, arbitrary report, weighted experiment]

The unnormalized bound needed by the setup calculation is a
conclusion of the two original inputs and application replay.
-/
theorem retained :
    (((kept s (skipped p)).map (link w n Z)).card:ℝ)*denom≤
      ((∑ y, bill p y : ℕ):ℝ)+(e+extra p μ)*Fintype.card (Trial w n Z) := by
  have good (t) := conditions (p.slot t)
  have base : Nonempty (RealTape w n Z) := ⟨(fun _ => ⟨0,by positivity⟩,Classical.ofNonempty)⟩
  have full := base.map (link w n Z)
  have ge : 0<Fintype.card (Trial w n Z) := Fintype.card_pos
  rw [add_mul,extra,div_mul_cancel₀ _ (by positivity)]
  exact (count p μ bad).trans
    (add_le_add (h.extraction good) (add_le_add (h.comparison good) le_rfl))

def reduction (bad : falseAt p s) (h : Paper p μ e) : Prefix s p.g (e+extra p μ) where
  nn := add_nonneg h.nn (div_nonneg (sum_nonneg fun i _ => pos p μ .old i) (by positivity))
  skipped := skipped p
  small := small p
  bills := bill p
  same := linked _
  unpaid y a := by rw [bill,liftTrial,dif_neg a]
  extracted := retained p μ bad h

end
end Akita.Q4Reduced
