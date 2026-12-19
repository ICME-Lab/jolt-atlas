import Akita.Q4Transit

/-! I0823. Bind the middle verifier to the terminal component. -/
namespace Akita.Q4Handoff
open Q4Program Q4Question Q4Transit Q4Field Q4OpenTail
open scoped Q4Field
noncomputable section
variable {k : ℕ} {W : Type} {b : Book} {w : W} {m : Q4System.Mode} {l : Script}

structure Offer where
  point : Q4OpenView.Start
  base : Q4Remit.Entry
structure Out where
  offer : Offer
  final : Q4OpenView.Out

def checkpoint (i : Lead) (y : Early m) (a : Offer) : Q4RootFlow.StartAt m :=
  ⟨a.point,i.header,a.base,y.range⟩
def target (z : Out) := Q4OpenView.points z.offer.point z.final
def combine (i : Lead) (y : Early m) (d : W → Data k) (q : Flow W Offer l) :
    Flow W Out (l++script m) :=
  bind q fun a => liftOut (Out.mk a) (Q4RootFlow.stage (checkpoint i y a) (root ∘ d))
def received (v : Data k) (a : Offer) :=
  Q4OpenView.low a.point (physical v) ∧ Q4Remit.part v.first.a.x a.base=0

variable {i : Lead} {y : Early m} {d : W → Data k} {q : Flow W Offer l} {z : Out}

/--
id: F6976
from: [I0823, F6872, F6873, F6971]
keywords: [suffix boundary, ordered middle verifier, one native scalar]

Split the public replay once. The same prefix fixes the entry,
low points and low tables used in the remaining proof.
-/
theorem split (t : Gives b w (combine i y d q) z) :
    Gives b w q z.offer ∧
    Gives b w (Q4RootFlow.stage (checkpoint i y z.offer) (root ∘ d)) z.final := by
  obtain ⟨a,u,v⟩ := cut t
  obtain ⟨r,h,rfl⟩ := output v
  exact ⟨u,h⟩

/--
id: F6977
from: [I0823, F6971, F6974, F6975, F6976]
keywords: [second checkpoint, conditional return, active words, decoded source]

At the second segment the middle verifier need only justify its
return on active words and after both low vectors and zero of
the signed base entry have been recovered. Its starting state
does not include any first-segment safety promise.
-/
theorem restore (t : Gives b w (combine i y d q) z) (safe : Safe b)
    (a : Q4FrontRead.Assigned (front i) (d w).first)
    (x : (d w).first.source.bit=Q4Store.get (d w).first.a.x)
    (row : Q4RootRow.native (target z) (Q4RootFlow.grids (root (d w))) z.final.z)
    (u : Gives b w q z.offer → received (d w) z.offer → useWords (d w).first m →
        Q4FrontRead.Return (kind m) (front i) (d w).first y) :
    middle i (d w).first y := by
  obtain ⟨e,h⟩ := split t
  obtain ⟨j,p,r⟩ := Q4RootFlow.restore h safe (assignment (d w) a x) row
  exact pass (d w) r (u e ⟨j,p⟩)

/--
id: F6978
from: [I0823, F6871, F6950, F6968]
keywords: [full application tariff, two segments, maximum forecast]

A 4208-unit middle gives the former 7346 and 7361 at one slot,
with three additional units for every further slot.
-/
theorem debit (m : Q4System.Mode) {j : ℕ} (h : j≤77) (a : bill l=4208) :
    bill (Q4FrontFlow.script (width m) j)+bill (l++script m)=
      7343+3*j+(match m with | .head => 0 | .revised => 15) := by
  rw [Q4FrontFlow.debit _ h,Q4Program.add,a]
  cases m with
  | head => rw [Q4OpenTail.debit.1]; change 3065+3*j+(4208+70)=7343+3*j+0; omega
  | revised => rw [Q4OpenTail.debit.2]; change 3065+3*j+(4208+85)=7343+3*j+15; omega

end
end Akita.Q4Handoff
