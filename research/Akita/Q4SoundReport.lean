import Akita.Q4Reduced

/-! I0813. End-to-end conditional work theorem. The original
paper's two bounds refer to a single extractor distribution
for each projection, before the setup change of measure. -/
namespace Akita.Q4SoundReport
open Q4Experiment Q4Reduced Q4System Q4Request Q4Semantics Q4Admission
  Q4ProjectWork Q4Overhead Suffix Finset
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048

inductive Check
  | inspect
  | strict
  | decision

variable {k w n Q : ℕ} {r : Request} {m : Network k} {v : Mode} {Z : Type}
  (p j : Run w n Z v r m)

def wrong (m : Network k) (u : Q4Report.Report r) : Check → Prop
  | .inspect => u≠Q4Report.expected r m
  | .strict => u.generated=true ∧ ¬claim (machine m) r
  | .decision => ¬(u.generated=true ↔ claim (machine m) r)

variable (c : Check)

/--
id: F6746
from: [I0813, F6388, F6586]
keywords: [full predictions, strict acceptance, public decision, generation]

Both directions of the decision equivalence are covered as
well as the full inspection record on the supplied response.
-/
theorem outside (u : Q4Report.Report r) (a : wrong m u c) : ¬Q4Report.result r m u := by
  rintro ⟨e,t⟩
  cases c with
  | inspect => exact a e
  | strict => exact a.2 (t.mp a.1)
  | decision => exact a t

variable [Fintype Z]
def singleEvent := univ.filter fun x => p.accepts x ∧ wrong m (report p x) c
def jointEvent := univ.filter fun x =>
  p.accepts x ∧ j.accepts x ∧ report p x=report j x ∧ wrong m (report p x) c

/--
id: F6747
from: [I0813, F6746]
keywords: [false observation, one submission, strict checking]

Every tape in the single event meets the retained-event
argument's public precondition before discarding short runs.
-/
theorem one : falseAt p (singleEvent p c) := by
  intro x hx
  obtain ⟨a,b⟩ := (mem_filter.mp hx).2
  exact ⟨a,outside c _ b⟩

/--
id: F6748
from: [I0813, F6612, F6746]
keywords: [joint false acceptance, common report, same policy, two verifiers]

Equality of the reported answers is checked on the joint
event. The projections can make different decisions elsewhere.
-/
theorem two : falseAt p (jointEvent p j c) ∧ falseAt j (jointEvent p j c) := by
  constructor
  · intro x hx
    obtain ⟨a,_,_,b⟩ := (mem_filter.mp hx).2
    exact ⟨a,outside c _ b⟩
  intro x hx
  obtain ⟨_,a,e,b⟩ := (mem_filter.mp hx).2
  exact ⟨a,e ▸ outside c _ b⟩

variable {μ : Kernel p} {ν : Kernel j} {e f : ℝ}

def rate (p : Run w n Z v r m) (μ : Kernel p) (e : ℝ) :=
  if v=.head then e+extra p μ else e

/--
id: F6749
from: [I0813, F6743]
keywords: [conditional overhead, exact residual, original and revised]

Only the original mode retains a probability term for a
matching but unstable extracted trace.
-/
theorem residual : e+extra p μ=rate p μ e := by
  unfold rate
  cases v with
  | head => rw [if_pos rfl]
  | revised => rw [if_neg (by intro g;cases g),revised p μ rfl,add_zero]

variable [Nonempty Z] (hw : 128≤w) (hn : n≤Q4SetupPrefix.n) (q : 1≤Q)
  (a : Paper p μ e)
include hw hn q a

/--
id: F6750
from: [I0813, F6726, F6730, F6745, F6747, F6749]
keywords: [Qwen3 4B, single transcript, knowledge error, public result, 120 bits]

The remaining numerical hypotheses concern the original
comparison algorithm and any explicit original-mode residual.
-/
theorem single (cap : ∀ x, (p.g x).asked.card≤Q) :
    costs (singleEvent p c) (232*(Q:ℝ)+factor*rate p μ e+tail) ∧
    (rate p μ e≤23*(Q:ℝ) → bound (2^120) Q (singleEvent p c)) ∧
    (rate p μ e≤268435223*(Q:ℝ) → bound (2^100) Q (singleEvent p c)) := by
  rw [← residual]
  have h := reduction p μ (one p c) a
  exact ⟨Q4Measure.single _ _ _ hw hn h Q cap,Q4Budget.single hw hn h q cap⟩

variable (b : Paper j ν f)
include b

/--
id: F6751
from: [I0813, F6727, F6731, F6745, F6748, F6749]
keywords: [Qwen3 4B, shared lead, common output, paired work, 121 bits]

Only the original prover queries have a joint budget. Each
extraction has its own comparison cost and rerun allowance.
-/
theorem pair (cap : ∀ x, (p.g x).asked.card+(j.g x).asked.card≤Q) :
    let h := (rate p μ e+rate j ν f)/2
    costs (jointEvent p j c) (116*(Q:ℝ)+factor*h+tail) ∧
    (h≤11*(Q:ℝ) → bound (2^121) Q (jointEvent p j c)) ∧
    (h≤139*(Q:ℝ) → bound (2^120) Q (jointEvent p j c)) ∧
    (h≤268435339*(Q:ℝ) → bound (2^100) Q (jointEvent p j c)) := by
  rw [← residual,← residual]
  have h := reduction p μ (two p j c).1 a
  have t := reduction j ν (two p j c).2 b
  exact ⟨Q4Measure.pair _ _ _ hw hn h _ _ t Q cap,Q4Budget.pair hw hn h t q cap⟩

end
end Akita.Q4SoundReport
