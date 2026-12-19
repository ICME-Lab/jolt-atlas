import Akita.Q4FullPlan

/-! I0823. Chronological replay and the sole source identification. -/
namespace Akita.Q4FullPath
open Q4Question Q4Program Q4FullPlan Q4Application Q4DoubleCut Q4Transit
  Q4Handoff Q4Request Q4Semantics
noncomputable section
variable {k : ℕ} {r : Request} {net : Network k} {m : Q4System.Mode} {l : Script}
  (c : Inputs m r net) (q : Core c l)

structure Static : Prop where
  raw : ∀ i t, (c.view i t).a.x=c.raw t
  bit : ∀ i t, (c.view i t).source.bit=Q4Store.get (c.view i t).a.x
  words : ∀ i t, Q4FrontRead.Assigned (front (c.lead i)) (c.view i t)
  report : ∀ i t, Q4Public.describes r net (c.view i t).a (c.report i)

abbrev Record := Case (plan c q)
variable (y : Record c q)
def fromFirst : Q4Segment.Path (early c) := path₁ y
def before : Before c := cand₁ y
def after : After c := cand₂ y

/--
id: F6981
from: [I0823, F6877, F6970, F6980]
keywords: [first book, submitted early log, ordered public validation]

The first run uses only the original pair of decoded sources.
Its safety may be unknown at the second segment.
-/
theorem firstRun :
    Gives (notes₁ y) (before c q y) (start c (fromFirst c q y).start)
      (readFirst c (fromFirst c q y)) :=
  Q4RootFlow.program (l:=preMoves c) (early c).first (initial (plan c q))
    (start c) (fromFirst c q y) (before c q y) y.row.1.1

/--
id: F6982
from: [I0823, F6877, F6970, F6976, F6980]
keywords: [second book, posted histogram, ordered public validation]

The entire second run uses the extended source tuple.
-/
theorem lastRun :
    Gives (notes₂ y) (after c q y) (run c q y.path.start) (readLast c q y.path) :=
  Q4RootFlow.program (l:=l++Q4OpenTail.script m) (last c l).first (late (plan c q))
    (run c q) y.path (after c q y) y.row.1.2

/--
id: F6983
from: [I0823, F6587, F6955, F6971, F6980]
keywords: [native row equality, static trace, histogram, registered weight source]

Only the raw trace identification is used to reconcile the three
grids of the terminal program with those in the root certificate.
-/
theorem row (a : Static c) :
    Q4RootRow.native (target (readLast c q y.path))
      (Q4RootFlow.grids (root (source c (fromFirst c q y).start (after c q y))))
      (readLast c q y.path).final.z := by
  change Q4RootRow.native _ ⟨c.lines (after c q y).2,
    Q4RootRow.signed (c.view (fromFirst c q y).start (after c q y).1.2).a.x,
    c.weights (after c q y).1.1⟩ _
  rw [a.raw]
  exact y.row.2

/--
id: F6984
from: [I0823, F6583, F6973, F6981]
keywords: [first local implication, decoded trace, stability, report]

The first local implication now requires only the static layout.
All annotations including the hidden cubic are generated here.
-/
theorem earlyStep (a : Static c) (u : active (plan c q) y)
    (b : Safe (notes₁ y)) (h : laterGoal (plan c q) y) :
    firstGoal (plan c q) y := by
  let i := (fromFirst c q y).start
  let t := (before c q y).2
  have d : required m (c.view i t) := by
    intro g
    unfold Q4FrontFlow.stable
    rw [(a.report i t).1,a.raw]
    exact u.2 g
  exact Q4Transit.recover (m:=m) (i:=c.lead i) (d:=first c i) (f:=c.forecast i)
    (y:=readFirst c (fromFirst c q y)) (firstRun c q y) b (a.words i t) (a.report i t) d h

end
end Akita.Q4FullPath
