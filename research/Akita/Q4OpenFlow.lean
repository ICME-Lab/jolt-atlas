import Akita.Q4OpenView

/-! I0822. A public coefficient evaluation, a single trace
claim and the last two application responses. -/
namespace Akita.Q4OpenFlow
open Q4Program Q4Question Q4Field Q4OpenView Q4Remit Q4High Q4Low
  EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {W : Type} {b : Book} {w : W}

def script := Q4Ordinary.script 2 30 ++ [post E,draw Split 8,draw E 2]
def run (p : Start) (d : W → Data) (e : Entry) : Flow W Out script :=
  bind (Q4Ordinary.run 2 30
    (fun w x => project (vector e.2) x*project (vector (source (d w).x)) x) e.1
    (fun _ => 0)) fun u =>
  send fun v : E =>
  .gate (u.2=project (vector e.2) u.1*v) <|
  ask 8 (fun w => low p (d w)) (fun w => both p (d w)) fun a =>
  liftOut (Out.mk u v a) <|
    Q4TagFlow.quad (fun w => he p (d w) a) (fun w => te (d w) u v) (fun w => me p (d w) a)

structure Path (b : Book) (p : Start) (d : Data) (e : Entry) (y : Out) : Prop where
  trace : Q4Rounds.Run b 2
    (fun x => project (vector e.2) x*project (vector (source d.x)) x) e.1 y.u.1 y.u.2
  product : y.u.2=project (vector e.2) y.u.1*y.v
  high : Seen b 8 (low p d) (both p d) y.high
  batch : Q4LocalTests.Quad b (he p d y.high) (te d y.u y.v) (me p d y.high) y.z

variable {p : Start} {d : W → Data} {e : Entry} {y : Out}

/--
id: F6957
from: [I0822, F6872, F6873, F6874, F6875, F6880, F6901, F6956]
keywords: [signed openings, coefficient evaluation, high point, final batch]

The signed terminal evaluation is computed from the supplied
public entry. Its product and both arrays precede the high draw.
-/
theorem path (r : Gives b w (run p d e) y) : Path b p (d w) e y := by
  obtain ⟨x,h,t⟩ := cut r
  obtain ⟨v,j⟩ := sent t
  obtain ⟨a,z,k⟩ := asked j.2
  obtain ⟨g,l,rfl⟩ := output k
  have s := Q4Ordinary.plain h
  have u := Q4TagFlow.quadratic l
  exact ⟨s,j.1,z,u⟩

/--
id: F6958
from: [I0822, F6222, F6231, F6508, F6515, F6542, F6956, F6957]
keywords: [native scalar row, public points, signed linear equation, full low vectors]

One native equation on this candidate, a clean replay and the
public product suffice. No assumed evaluator or assumed separate
opening equality appears in the hypotheses.
-/
theorem restore (r : Gives b w (run p d e) y) (safe : Safe b)
    (a : Q4RootRow.native (points p y) (vectors (d w)) y.z) :
    low p (d w) ∧ part (d w).x e=0 := by
  have h := path r
  obtain ⟨u,v,g⟩ := Q4LocalTests.quad safe h.batch ((row _ _ _).mp a)
  have t : y.v=project (vector (source (d w).x)) y.u.1 := sub_eq_zero.mp v
  have m := Q4Rounds.inner safe _ _ h.trace (by rw [h.product,t])
  refine ⟨safe.read h.high ⟨sub_eq_zero.mp u,sub_eq_zero.mp g⟩ (by decide)
    (joint (hist p (d w)) (model p (d w))),?_⟩
  exact sub_eq_zero.mpr (m.trans (Q4Low.dot _ _))

/--
id: F6959
from: [I0822, F6871, F6881, F6957]
keywords: [30 quadratic rounds, two high points, one batch, price]

Only 70 field units are used from the fixed entry to the row.
-/
theorem debit : bill script=70 := by
  rw [script,Q4Program.add,Q4Ordinary.debit,bill,bill,bill,bill]
  rfl

end
end Akita.Q4OpenFlow
