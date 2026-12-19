import Akita.Q4Bridge

/-! I0807. Complete the second segment of the lookup with the
unconstrained histogram fixed at the second checkpoint. -/
namespace Akita.Q4AfterColumn
open Q4Question Q4Field Q4Histogram Q4Lookup Q4Column Q4Nine
  Q4Bags Q4Rational Q4Late Q4Guarded Suffix
open scoped Q4Field
noncomputable section

variable {Ω : Type*} (a : Transcript Ω) (w : Ω) (b : Book)
def sep :=
  let v := a.v w
  let z := a.z.get w
  let p := a.p.get w
  let h := a.h w
  Seen b 1 (a.g w=labels v.b h z ∧ numerator v z p=query v.b h p)
    (fun i => a.g w+i*numerator v z p=labels v.b h z+i*query v.b h p) (a.y.get w)

structure Column : Prop where
  pole : ∃ u, Q4Bridge.later (b:=b) (a.v w) (a.z.get w) u (a.h w) (a.p.get w)
  separate : sep a w b
  packets : Q4Rounds.Deferred b 2
    (operand a.e (a.v w) (a.z.get w) (a.p.get w) (a.y.get w) (a.h w))
    (a.g w) (a.y.get w*numerator (a.v w) (a.z.get w) (a.p.get w)) (a.x w) (a.t w)

/--
id: F6534
from: [I0807, F5961, F5962, F5964, F6511, F6513, F6533]
keywords: [late checkpoint, denominator, rational pole, separation, true histogram]

The 18 packets certify two terms fixed before the affine tag.
The posterior pole test exposes an equation on the earlier
candidate. This includes the zero-corner case.
-/
theorem column (r : Column a w b) (safe : Safe b) (e : passed a w) :
    Q4Bridge.Boundary (a.v w) (a.z.get w) := by
  have h := Q4Column.lift _ _ _ _ _ _ _ _ e.1
  have q := Q4Rounds.Run.sound r.packets safe (degree _ _ _ _ _ _) h.2
  rw [Q4Column.original] at q
  have t := safe.affine r.separate q
  obtain ⟨u,x⟩ := r.pole
  exact Q4Bridge.rational _ _ u _ _ safe x ⟨h.1,t.2⟩ (e.2.symm.trans t.1)

variable (v : Trial Ω) (s : Q4Late.Tape Ω)
def Tree (j : Slab) :=
  Q4RationalWalk.Tree b (terms v.a w) (v.d.frac j) (v.q w j) (s.f j).index
    ((s.f j).x w) ((s.f j).line w) (s.t j w)

structure Stage : Prop where
  beginCheck : Column v.a w b
  forest : ∀ j, Tree w b v s j
  tag : Seen b 1 (s.old w=0 ∧ errors v s w=0)
    (fun i => s.old w+AffineBatch.form (errors v s w) i=0) (s.x.get w)

/--
id: F6535
from: [I0807, F6000, F6190, F6510, F6527]
keywords: [five fraction trees, one seven-entry tag, recovered pole, unknown earlier scalar]

One tag query and five rational walks recover the old residual
and the column endpoint at the same histogram.
-/
theorem roots (r : Stage w b v s) (safe : Safe b)
    (g : guards v w) (z : residual v s w=0) : s.old w=0 ∧ passed v.a w := by
  have a := safe.tags r.tag z
  obtain ⟨x,t,k⟩ := Q4Late.split v s w g a.2
  exact ⟨a.1,late _ _ _ _ g.1 t k fun j =>
    Q4RationalWalk.Tree.sound (r.forest j) safe (sub_eq_zero.mp (x j))⟩

/--
id: F6536
from: [I0807, F6528, F6534, F6535]
keywords: [late segment, histogram-free conclusion, surviving charge, exact earlier data]

Only the first checkpoint's quantities remain in the two conclusions.
-/
theorem restore (r : Stage w b v s) (safe : Safe b)
    (g : guards v w) (z : residual v s w=0) :
    s.old w=0 ∧ Q4Bridge.Boundary (v.a.v w) (v.a.z.get w) := by
  obtain ⟨x,t⟩ := roots w b v s r safe g z
  exact ⟨x,column _ w b r.beginCheck safe t⟩

end
end Akita.Q4AfterColumn
