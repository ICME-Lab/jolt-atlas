import Akita.Q4RootFlow

/-! I0823. What the second segment must give to the first.
Only the first transcript and trace candidate occur in this predicate. -/
namespace Akita.Q4Transit
open Q4Question Q4Program Q4OpenTail Q4Request Q4Semantics Q4Report
noncomputable section
variable {k j : ℕ} {W : Type} {b : Book} {w : W} {m : Q4System.Mode}

structure Lead where
  header : Q4PublicProbe.Header
  plan : Q4Bank.Plan
  screen : Q4ScoreView.Public
def front (i : Lead) : Q4FrontFlow.Public := ⟨i.header.ones,i.plan,i.screen⟩
abbrev Early (m : Q4System.Mode) := Q4FrontFlow.Out (width m)
abbrev First (k : ℕ) := Q4FrontFlow.Data k
def required (m : Q4System.Mode) (d : First k) := m=.head → Q4FrontFlow.stable d
def useWords (d : First k) : Q4System.Mode → Prop
  | .head => Q4FrontFlow.stable d
  | .revised => Q4FrontRead.enabled d
def delayed (d : First k) : (m : Q4System.Mode) → Early m → Prop
  | .head, _ => True
  | .revised, y => (∀ i, Q4RangeDirect.digit d.source y.range i=0) ∧
      Q4Recover.rebuilt d.source (Q4Raw.ext d.a.x)
def middle (i : Lead) (d : First k) (y : Early m) :=
  delayed d m y ∧ (useWords d m → Q4FrontRead.Return (kind m) (front i) d y)

variable {r : Request} {net : Network k} {z : Report r}
  {i : Lead} {d : W → First k} {y : Early m}
  {f : Q4FrontFlow.Forecast W (width m) j}

/--
id: F6973
from: [I0823, F6952, F6953, F6966]
keywords: [middle predicate, first checkpoint, no histogram, complete report]

The original branch consumes its independent stability premise.
In the revised branch the two delayed conditions occur outside
the implication, so that the first segment can activate it.
-/
theorem recover (u : Gives b w (Q4FrontFlow.run (kind m) (front i) d f) y)
    (safe : Safe b) (a : Q4FrontRead.Assigned (front i) (d w))
    (id : Q4Public.describes r net (d w).a z) (need : required m (d w))
    (g : middle i (d w) y) : result r net z := by
  cases m with
  | head => exact Q4FrontRead.original u safe a id (need rfl) (g.2 (need rfl))
  | revised => exact Q4FrontRead.revised u safe a id ⟨g.1.1,g.1.2,g.2⟩

structure Data (k : ℕ) where
  first : First k
  hist : Q4RootRow.Grid 26
  model : Q4RootRow.Grid 32

def root (v : Data k) : Q4RootFlow.Candidate :=
  ⟨v.hist,v.first.a.x,v.model,v.first.source⟩
def physical (v : Data k) := Q4RootFlow.decode (root v)

/--
id: F6974
from: [I0823, F6966, F6971, F6973]
keywords: [delayed condition, projection, same physical candidate]

The conditions at the root descend without any dependence on
the model and histogram grid values.
-/
theorem pass (v : Data k)
    (e : extra v.first.source (physical v) m y.range)
    (a : useWords v.first m → Q4FrontRead.Return (kind m) (front i) v.first y) :
    middle i v.first y := by
  refine ⟨?_,a⟩
  cases m <;> exact e

/--
id: F6975
from: [I0823, F6962, F6971]
keywords: [static source assignment, raw bit positions, same count header]

No word-value equality beyond the agreed count header and bit
locations is needed to run the terminal component.
-/
theorem assignment (v : Data k)
    (a : Q4FrontRead.Assigned (front i) v.first)
    (x : v.first.source.bit=Q4Store.get v.first.a.x) :
    assigned i.header (root v).words (physical v) := ⟨a.count,x⟩

end
end Akita.Q4Transit
