import Akita.Q4AtMatrix

/-! I0807. The row obligation after the matrix. -/
namespace Akita.Q4AtRow
open Q4Field Q4Question Q4LocalTests Q4Cubic
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {k : ℕ} (w : Ω) (b : Book) (t : Tape Ω)
structure Cubic : Prop where
  run : Q4Rounds.Run b 3 (test (t.a w)) (t.g w) (t.x w) (t.t w)
  tags : Seen b 1 (prior t w=0 ∧ errors t w=0)
    (fun i => prior t w+AffineBatch.form (errors t w) i=0) (t.r.get w)

/--
id: F6557
from: [I0807, F6140, F6141, F6142, F6510, F6513]
keywords: [cubic row, 32 reports, 17 rounds, true row sum]

The posted sum and the preceding scalar enter the single
tag check together. All 32 reports are recovered first.
-/
theorem row (r : Cubic w b t) (safe : Safe b) (ok : passed t w) :
    t.old w+∑ j, actual (t.a w) j=0 := by
  have h := safe.tags r.tags ok.2
  have x : t.u w=report (t.a w) (t.x w) := sub_eq_zero.mp h.2
  have y := r.run.sound safe (degree _) (by rw [ok.1,x,test])
  rw [← Q4Cubic.sum,← y]
  exact h.1

variable {a : Ω → Q4State.Candidate k} (q : Q4Implicit.Tape a) (v : Q4Return.Packet a)
structure Stage : Prop where
  rows : Probe b (Q4RowProbe.offset (Q4Return.data q) v.v w)
    (Q4Stage.errors (Q4Return.data q w)) (v.x.get w)
  last : Cubic w b v.v

/--
id: F6558
from: [I0807, F6146, F6147, F6159, F6182, F6541, F6557]
keywords: [24 row equations, header recovery, signed residual, direction tests]

The prior scalar is independent of the joint probe despite its
decomposition into the actual old charge and a row contribution.
-/
theorem restore (eta later : Ω → E) (r : Stage w b q v) (safe : Safe b)
    (ly : Q4Return.placed q eta later v w) (ok : passed v.v w) :
    Q4Return.restored q eta later w=0 ∧ Q4Bank.checks (a w) (q.d w) := by
  have x := row w b _ r.last safe ok
  rw [Q4Stage.equal _ _ _ ly.1.1,ly.1.2,← add_assoc] at x
  have y := probe safe r.rows (by decide) x
  exact ⟨(Q4Return.recover q eta later v w ly).symm.trans y.1,
    Q4RowFold.headers _ _ (q.r w) (q.c.get w) (Q4Implicit.p q w)
      (q.rho.get w) (Q4Stage.recover _ y.2)⟩

end
end Akita.Q4AtRow
