import Akita.Q4PublicProbe

/-! I0822. Same public terminal result for both modes.
Only the recoded mode draws the extra projection. -/
namespace Akita.Q4OpenTail
open Q4Field Q4Question Q4Program Q4OpenView Q4System Q4Remit Q4PublicProbe
open scoped Q4Field
noncomputable section

def width : Mode → ℕ
  | .head => 4
  | .revised => 2
def kind : (m : Mode) → Q4FrontFlow.Mode (width m)
  | .head => Q4FrontFlow.legacy
  | .revised => Q4FrontFlow.changed
def script : Mode → Script
  | .head => Q4OpenFlow.script
  | .revised => [draw Q4LastTag.Fresh 15] ++ Q4OpenFlow.script

variable {W : Type} {b : Book} {w : W}
def run (p : Start) (d : W → Data) (h : Header) (s : W → Q4Words.Source) (e : Entry) :
    (m : Mode) → Q4RangeFlow.Out (width m) → Flow W Out (script m)
  | .head, _ => Q4OpenFlow.run p d e
  | .revised, r =>
    bind (Q4RangeDirect.probe s (fun w => Q4Raw.ext (d w).x) r (fun w => part (d w).x e))
      fun z => Q4OpenFlow.run p d (write h r e z)

def extra (s : Q4Words.Source) (d : Data) : (m : Mode) → Q4RangeFlow.Out (width m) → Prop
  | .head, _ => True
  | .revised, r => (∀ i, Q4RangeDirect.digit s r i=0) ∧
      Q4Recover.rebuilt s (Q4Raw.ext d.x)

def assigned (h : Header) (s : Q4Words.Source) (d : Data) :=
  s.ones=h.ones ∧ s.bit=Q4Store.get d.x

variable {p : Start} {d : W → Data} {s : W → Q4Words.Source} {e : Entry} {y : Out}
  {h : Header} {m : Mode} {r : Q4RangeFlow.Out (width m)}

/--
id: F6966
from: [I0822, F6872, F6918, F6958, F6965]
keywords: [unified terminal, native scalar, raw signed table, early assignment, delayed checks]

Both modes recover the full low vectors and zero value of the
entry fixed before any extra draw. The recoded mode additionally
recovers all delayed checks. No interpretation of the prior entry
in terms of virtual tables is needed.
-/
theorem restore (u : Gives b w (run p d h s e m r) y) (safe : Safe b)
    (f : assigned h (s w) (d w))
    (a : Q4RootRow.native (points p y) (vectors (d w)) y.z) :
    low p (d w) ∧ part (d w).x e=0 ∧ extra (s w) (d w) m r := by
  cases m with
  | head =>
    rw [run] at u
    have t := Q4OpenFlow.restore u safe a
    exact ⟨t.1,t.2,trivial⟩
  | revised =>
    rw [run] at u
    obtain ⟨z,t,l⟩ := cut u
    obtain ⟨v,g⟩ := Q4OpenFlow.restore l safe a
    rw [exactValue _ _ _ _ (s w) _ f.1 f.2] at g
    have q := Q4RangeDirect.clear t safe g
    exact ⟨v,q⟩

/--
id: F6967
from: [I0822, F6917, F6966]
keywords: [changed opening, activation, unordered private labels, low vector independence]

Given a clean count program with the same source, a successful
native row already forces good counts and stability. No equation
involving a virtual word or a candidate-dependent score is needed.
-/
theorem activate {V : Type} {t : V → Q4Words.Source} {v : V} {l : Book}
    {r : Q4RangeFlow.Out 2}
    (u : Gives b w (run p d h s e .revised r) y) (safe : Safe b)
    (f : assigned h (s w) (d w)) (a : Q4RootRow.native (points p y) (vectors (d w)) y.z)
    (j : Gives l v (Q4RangeFlow.run Q4RangeFlow.changed t h.ones) r) (ok : Safe l)
    (eq : t v=s w) :
    Q4Checksums.good (s w) ∧ (∀ g, Q4Early.Stable g (Q4Raw.ext (d w).x)) ∧
    Q4Recover.typed (s w) := by
  have z := (restore u safe f a).2.2
  rw [extra] at z
  rw [← eq] at z ⊢
  rw [← f.1,← eq] at j
  exact Q4RangeDirect.activate j ok z.1 z.2

/--
id: F6968
from: [I0822, F6871, F6959, F6966]
keywords: [two terminal fees, actual draw order, extra probe]

The extra draw adds exactly 15 units and no additional native row.
-/
theorem debit : bill (script .head)=70 ∧ bill (script .revised)=85 := by
  refine ⟨Q4OpenFlow.debit,?_⟩
  rw [script,Q4Program.add,Q4OpenFlow.debit,bill,bill]
  rfl

end
end Akita.Q4OpenTail
