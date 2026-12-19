import Akita.Q4Handoff

/-! I0823. Two concrete chronological policies. The first source is
the pair of model and trace, the last includes a new histogram. -/
namespace Akita.Q4FullPlan
open Q4Sources Q4Transit Q4Handoff Q4Program Q4Chronology Q4Segment Q4Field
  Q4Request Q4Semantics Q4OpenTail
open scoped Q4Field
noncomputable section
variable {k : ℕ} {r : Request} {net : Network k} {m : Q4System.Mode} {l : Script}

structure Inputs (m : Q4System.Mode) (r : Request) (net : Network k) where
  model : Source
  trace : Source
  hist : Source
  S : Type
  lead : S → Lead
  report : S → Q4Report.Report r
  modelRoot : model.Root
  ref : Reference model modelRoot
  traceRoot : S → trace.Root
  weights : model.Data → Q4RootRow.Grid 32
  raw : trace.Data → Q4Raw.Raw
  lines : hist.Data → Q4RootRow.Grid 26
  view : S → trace.Data → First k
  j : ℕ
  cap : j≤77
  forecast : S → Q4FrontFlow.Forecast (model.Data × trace.Data) (width m) j

/--
id: F6979
from: [I0823, F6871, F6877]
keywords: [positive debit, nonempty format, chronological policy]

A positive fee guarantees an actual first question.
-/
theorem sized (a : 0<bill l) : 0<l.length := by
  cases l with
  | nil => exact False.elim (Nat.lt_irrefl _ a)
  | cons => exact Nat.succ_pos _

variable (c : Inputs m r net)
abbrev Before := c.model.Data × c.trace.Data
abbrev After := Before c × c.hist.Data
abbrev preMoves := Q4FrontFlow.script (width m) c.j
abbrev early := fmt c.S (preMoves c) (sized (by
  rw [preMoves,Q4FrontFlow.debit _ c.cap]
  exact Nat.add_pos_left (by decide) _))
def first (s : c.S) (w : Before c) := c.view s w.2
def start (s : c.S) := Q4FrontFlow.run (kind m) (front (c.lead s))
  (first c s) (c.forecast s)
def readFirst (x : Path (early c)) : Early m := Q4RootFlow.read (start c x.start) x.log
def mid (x : Path (early c)) (a : c.trace.Data) :=
  middle (c.lead x.start) (c.view x.start a) (readFirst c x)

structure Late where
  x : Path (early c)
  histRoot : c.hist.Root
  total : E

abbrev last (l : Script) := fmt (Late c) (l++script m) (sized (by
  rw [Q4Program.add]
  apply Nat.add_pos_right
  cases m with
  | head => exact Q4OpenTail.debit.1.symm ▸ (by decide : 0<70)
  | revised => exact Q4OpenTail.debit.2.symm ▸ (by decide : 0<85)))
abbrev Core (l : Script) := c.S → Early m → E → (After c → Data k) → Flow (After c) Offer l
def source (s : c.S) (v : After c) : Data k :=
  ⟨first c s v.1,c.lines v.2,c.weights v.1.1⟩
variable (q : Core c l)
def inner (x : Late c) := q x.x.start (readFirst c x.x) x.total (source c x.x.start)
def run (x : Late c) := combine (c.lead x.x.start) (readFirst c x.x)
  (source c x.x.start) (inner c q x)
def readLast (x : Path (last c l)) := Q4RootFlow.read (run c q x.start) x.log

def plan : Q4Application.Plan r net where
  mode := m
  model := c.model
  trace := c.trace
  hist := c.hist
  f := early c
  l := last c l
  erase x := x.x
  modelRoot := c.modelRoot
  ref := c.ref
  traceRoot := c.traceRoot
  histRoot x := x.histRoot
  raw := c.raw
  report := c.report
  mid := mid c
  first i x w := atStep w (start c x.1) i x.2
  second i x w := atStep w (run c q x.1) i x.2
  weights := c.weights
  lines := c.lines
  points x := target (readLast c q x)
  batch x := (readLast c q x).final.z
  checked x := Q4RootFlow.valid (start c x.start.x.start) x.start.x.log ∧
    Q4RootFlow.valid (run c q x.start) x.log

/--
id: F6980
from: [I0823, F6583, F6969, F6970, F6973, F6976, F6979]
keywords: [fixed early lead, last commitment, no later certificate, same middle predicate]

All choices of the histogram and posted total lead to exactly
the same first state and same goal on a fixed prefix and trace.
-/
theorem forget (x : Path (early c)) (g : c.hist.Root) (t : E) (a : c.trace.Data) :
    (plan c q).mid ((plan c q).erase (⟨x,g,t⟩ : Late c)) a ↔
      middle (c.lead x.start) (c.view x.start a) (readFirst c x) := Iff.rfl

end
end Akita.Q4FullPlan
