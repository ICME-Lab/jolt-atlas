import Akita.Q4Completion

/-! I0814. Forwarded verifier calls are billed once. On short
simulations do not expand the returned proof. -/
namespace Akita.Q4Forward
open Q4Completion Q4Visits Q4System Q4Ledger Q4Folds Q4Admission Q4Untouched
  Q4Experiment Q4Evidence Q4Request Q4Semantics Finset
open scoped Classical
noncomputable section
variable {X : Type} {v : Mode} {f : X → ℕ}

structure Charges (v : Mode) (f : X → ℕ) where
  sent : Finset X
  cheap : Finset X
  expand : Finset X
  replay : Finset X
  earlier : cheap ⊆ sent
  max : ∀ i ∈ sent, f i≤232
  low : ∀ i ∈ cheap, f i≤1
  shared : replay ⊆ expand
  debit : (∑ i ∈ expand, f i)≤completion v+2+Q4Folds.cap

variable (g : Charges v f)

def final := if g.cheap.card<41 then ∅ else g.expand ∪ g.replay

/--
id: F6772
from: [I0814, F6598, F6606, F6763, E05777]
keywords: [internal verification, recheck, same key, null submission]

The set of positive-price addresses in the final verification
is contained in the expansion pass or empty. The short simulator
performs neither pass on a positive-price statement.
-/
theorem budget : (∑ i ∈ final g, f i)≤completion v+2+Q4Folds.cap ∧
    (g.cheap.card<41 → (∑ i ∈ final g, f i)=0) := by
  unfold final
  split
  · simp
  · rename_i h
    rw [union_eq_left.mpr g.shared]
    exact ⟨g.debit,fun e => (h e).elim⟩

def history : History v f :=
  ⟨g.sent,g.cheap,final g,g.earlier,g.max,g.low,(budget g).1,(budget g).2⟩

/--
id: F6773
from: [I0814, F6607, F6772]
keywords: [all forwarded queries, verifier simulation, aggregate fee, weighted address]

In the knowledge error both passes and the author's visits
cost at most 232 times the author's distinct forwarded visits.
-/
theorem affordable : charge (history g)≤232*g.sent.card := actual _

variable {w n k : ℕ} {Z : Type} {r : Request} {m : Network k}

structure Simulation (w n : ℕ) (Z : Type) (v : Mode) (r : Request) (m : Network k) where
  slot : Seed w n → Slot v r m
  first : ∀ x : RealTape w n Z, (slot x.1).p.f.Start
  accepts : RealTape w n Z → Prop
  X : Type
  fee : X → ℕ
  ledger : RealTape w n Z → Charges v fee
  guards : Type
  rest : Type
  fg : Fintype guards
  fr : Fintype rest
  key : RealTape w n Z ≃ Tape guards rest
  author : rest → Author guards
  before : ∀ x, (asked (author (key x).1) (key x).2).card=(ledger x).cheap.card
  complete : ∀ x, accepts x → passes author (key x)

variable (p : Simulation w n Z v r m)

def lane : Run w n Z v r m where
  slot := p.slot
  first := p.first
  accepts := p.accepts
  A := p.X
  fee := p.fee
  g x := history (p.ledger x)
  guards := p.guards
  rest := p.rest
  fg := p.fg
  fr := p.fr
  key := p.key
  play := script p.author
  visits x := by rw [Q4Play.seen,script,recorded];exact p.before x
  cost x e := forecast _ _ (p.complete x e)

/--
id: F6774
from: [I0814, F6769, F6770, F6772, F6773]
keywords: [Qwen proof, two phases, digest expansion, query budget]

The projection's budget is inherited from the author, even
when digest expansion itself requires oracle calls.
-/
theorem original (x : RealTape w n Z) :
    ((lane p).g x).asked=(p.ledger x).sent ∧
    charge ((lane p).g x)≤232*(p.ledger x).sent.card := ⟨rfl,affordable _⟩

end
end Akita.Q4Forward
