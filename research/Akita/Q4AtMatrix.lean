import Akita.Q4AtMoments

/-! I0807. Price each of the two scalar questions and follow
both shifted inner products through the same matrix. -/
namespace Akita.Q4AtMatrix
open Q4Question Q4Field Q4Matrix Q4Route Q4Carry Q4Cube
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {I : Type} [Fintype I] (s : Tape Ω I) (w : Ω) (b : Book)

def rhs := theta (s.u w)*L s w+s.d w*X s w+s.d w*Y s w
structure Stage : Prop where
  row : Q4Rounds.Run b 3 (rows (s.m w)) (s.goal w) (s.x w) (s.t w)
  act : Q4Rounds.Deferred b 2 (active (s.m w) (s.x w)) (s.t w) (-L s w) (s.u w) (s.c w)
  tag : Seen b 1 (s.c w=rhs s w ∧ s.d w=Z s w)
    (fun i => s.c w+i*s.d w=rhs s w+i*Z s w) (s.l.get w)
  col : Q4Rounds.Deferred b 2 (Q4Route.col s w) (announced s w) (-price s w) (s.y w) (s.g w)
  final : Seen b 1 (s.old w=s.goal w ∧ s.g w=last s w)
    (fun i => s.old w+i*s.g w=s.goal w+i*last s w) (s.gamma.get w)

/--
id: F6555
from: [I0807, F6205, F6209, F6210, F6213, F6511, F6513]
keywords: [matrix, lambda, delayed direct term, restored activation, affine split]

A correct final scalar report suffices for the two delayed
terms. In particular the projected factor is fixed before its tag.
-/
theorem second (r : Stage s w b) (safe : Safe b) (e : s.g w=last s w) :
    s.c w+theta (s.u w)*(-L s w)=active (s.m w) (s.x w) (s.u w) := by
  have v := Q4Rounds.Run.sound r.col safe (quadratic _ _ _ _ _) (by
    rw [e,last,mul_neg,add_neg_cancel_right])
  rw [announced,price,col,Q4Contract.columns] at v
  have a := safe.affine r.tag (by unfold rhs X L Z; linear_combination v)
  rw [a.1,rhs,Q4Contract.active]
  rw [a.2]
  unfold X Y Z
  ring

/--
id: F6556
from: [I0807, F6203, F6204, F6206, F6214, F6511, F6513, F6555]
keywords: [matrix, cubic row, active product, direct column, scalar recovery]

The initial matrix sum cancels the posted term, with no
division by a challenge or a delayed coefficient.
-/
theorem restore (r : Stage s w b) (safe : Safe b) (e : Q4Route.residual s w=0) :
    Q4Route.opened s w=0 := by
  unfold Q4Route.residual at e
  have a := safe.affine r.final (by linear_combination e)
  have v := Q4Rounds.Run.sound r.act safe (pair _ _).1 (second s w b r safe a.2)
  rw [(pair _ _).2] at v
  unfold L at v
  have u := r.row.sound safe (cubic _) (by rw [rows]; linear_combination v)
  exact sub_eq_zero.mpr (a.1.trans (u.trans (Q4Contract.start _)))

end
end Akita.Q4AtMatrix
