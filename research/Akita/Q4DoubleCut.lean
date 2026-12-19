import Akita.Q4Sources

/-! I0808. Deterministic extension of Proposition 10.44 by
two checkpoints in the sense of Definition 10.16. -/
namespace Akita.Q4DoubleCut
open Q4Segment Q4Sources Q4Question
noncomputable section

structure Protocol where
  early : Format
  late : Format
  before : late.Start → Path early
  first : Source
  extra : Source
  initial : early.Start → first.Root
  added : late.Start → extra.Root
  head : Policy early first.Data
  tail : Policy late (first.Data × extra.Data)
  accepts : Path late → first.Data × extra.Data → Prop

variable (p : Protocol)
def roots (l : p.late.Start) : (join p.first p.extra).Root :=
  (p.initial (p.before l).start,p.added l)

/-- Forget unused fields of a root certificate. The applications
read the prefix and decoded states, while comparison retains the
original source certificates. -/
structure Cert where
  path : Path p.late
  src : (join p.first p.extra).State
  ok : (join p.first p.extra).valid (roots p path.start) src
  row : p.accepts path ((join p.first p.extra).decode src)

variable {p} (y : Cert p)
def path₁ := p.before y.path.start
def cand₁ := p.first.decode y.src.1
def cand₂ : p.first.Data × p.extra.Data := (join p.first p.extra).decode y.src
def good₂ := p.tail.goal y.path.start (cand₂ y)
def good₁ := p.head.goal (path₁ y).start (cand₁ y)
def notes₂ := book p.tail y.path (cand₂ y)
def notes₁ := book p.head (path₁ y) (cand₁ y)

variable (p)
abbrev Y₂ := {y : Cert p // good₂ y}
abbrev Y₁ := {y : Y₂ p // good₁ y.val}

structure Local : Prop where
  second : ∀ y : Cert p, Safe (notes₂ y) → good₂ y
  first : ∀ y : Y₂ p, Safe (notes₁ y.val) → good₁ y.val

variable {p} {T : Type}

def collide₁ (a : Compare p.first T) (y z : Cert p)
    (e : (path₁ y).start=(path₁ z).start) (u : cand₁ y≠cand₁ z) : T := by
  have h : p.first.valid (p.initial (path₁ z).start) z.src.1 := z.ok.1
  rw [← e] at h
  exact a _ _ _ y.ok.1 h u

def collide₂ (a : Compare p.first T) (d : Compare p.extra T) (y z : Cert p)
    (e : y.path.start=z.path.start) (u : cand₂ y≠cand₂ z) : T := by
  have h := z.ok
  rw [← e] at h
  exact paired a d _ _ _ y.ok h u

/--
id: F6579
from: [I0808, F6576, F6577, E05727]
keywords: [item vi, two cuts, early commitment, deferred histogram, adaptive continuation]

At the first cut the later commitment and its opening may differ
freely. At the second cut the entire ordered triple is compared.
Both comparison maps take the same kind of output witness.
-/
theorem binding (a : Compare p.first T) (d : Compare p.extra T) :
    (∀ y z : Y₂ p, (path₁ y.val).start=(path₁ z.val).start →
      cand₁ y.val≠cand₁ z.val → Nonempty T) ∧
    (∀ y z : Cert p, y.path.start=z.path.start → cand₂ y≠cand₂ z → Nonempty T) :=
  ⟨fun y z e u => ⟨collide₁ a y.val z.val e u⟩,fun y z e u => ⟨collide₂ a d y z e u⟩⟩

/--
id: F6580
from: [I0808, F6569, F6570, F6571, F6572]
keywords: [item vii, late segment, checkpoint, histogram root, public prefix]

Every root certificate has terminal bit zero in the second
segment. If the middle test fails, its initial bit is one.
-/
theorem later (h : Local p) :
    (¬good₂ y → D p.tail y.path (cand₂ y) 0) ∧
    ¬D p.tail y.path (cand₂ y) p.late.n :=
  ⟨beginAt _ _ _,finish _ _ _ (h.second y)⟩

/--
id: F6581
from: [I0808, F6570, F6571, F6572, F6580]
keywords: [item vii, first segment, surviving certificate, initial statement]

For the first cut use only those certificates retained by the
second cut. There is no fee for choosing a continuation here.
-/
theorem earlier (h : Local p) (c : Y₂ p) :
    (¬good₁ c.val → D p.head (path₁ c.val) (cand₁ c.val) 0) ∧
    ¬D p.head (path₁ c.val) (cand₁ c.val) p.early.n :=
  ⟨beginAt _ _ _,finish _ _ _ (h.first c)⟩

def Witness (p : Protocol) (i : p.early.Start) (u : p.first.State) :=
  p.first.valid (p.initial i) u ∧ p.head.goal i (p.first.decode u)

/--
id: F6582
from: [I0808, F6579, F6580, F6581]
keywords: [item viii, relation, extracted early state, two candidate filters]

The witness of the initial statement needs only its original
commitments. The late commitment is absent from the relation.
-/
theorem witness (c : Y₁ p) :
    Witness p (path₁ c.val.val).start c.val.val.src.1 :=
  ⟨c.val.val.ok.1,c.property⟩

end
end Akita.Q4DoubleCut
