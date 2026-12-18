import Akita.Q4Column

/-! I0786. One proof through both cuts of the lookup, without
conditioning the tape on the stability of the lead. -/
namespace Akita.Q4Lookup
open Q4Tape Q4Field Q4Histogram Q4Column Suffix Finset
open scoped Q4Field
noncomputable section
variable {Ω : Type*} [Fintype Ω]

def stable (v : Input) := Q4Early.Stable v.b.gate v.b.ext

/--
id: F5966
from: [I0786, F5894, F5936]
keywords: [late pole, fixed histogram, label total, same tape]

At the late sample keep the label equation alongside the rational
test. A separate label equation need not hold on the other tapes.
-/
theorem recover (v : Ω → Input) (z : Ω → E) (h : Ω → Lines) (p : Draw Ω E)
    (dv : Fixed p v) (dz : Fixed p z) (dh : Fixed p h) :
    Cost (Q E) 971571199
      (fun w => (v w).m.eval (z w)=labels (v w).b (h w) (z w) ∧
        Pole (v w) (z w) (h w) (p.get w))
      (fun w => Match (v w) (z w) (h w) ∧ (v w).m.eval (z w)=labels (v w).b (h w) (z w)) := by
  have t : Late (fun w => Pole (v w) (z w) (h w) (p.get w))
      (fun w => Match (v w) (z w) (h w)) := by
    refine ⟨p,fun w => ⟨v w,z w,h w,fun a => ?_⟩⟩
    simp only [dv w a,dz w a,dh w a,p.read,imp_self,and_self]
  exact t.cost.map fun _ m n => ⟨m.2,fun a => n ⟨a,m.1⟩⟩

/--
id: F5967
from: [I0786, I0784, F5892, F5935]
keywords: [early premise, agreement, adaptive histogram, implication, stability]

A deterministic statement on a possibly unstable input. The cost
of unstable leads is not included. The implication makes no claim
about their recovered gate values.
-/
theorem read (v : Ω → Input) (z : Draw Ω E) (h : Ω → Lines) (d : Fixed z v) :
    Cost (Q E) 3
      (fun w => Match (v w) (z.get w) (h w) ∧
        (v w).m.eval (z.get w)=labels (v w).b (h w) (z.get w))
      (fun w => stable (v w) → Valid (v w)) := by
  apply Q4Tape.scalar z
  intro w s hit
  have a (u : E) (e : u ∈ s) := hit u e
  simp only [d w,z.read] at a
  by_cases ne : s.Nonempty
  · obtain ⟨j,hj⟩ := ne
    have bad := (a j hj).2
    push Not at bad
    exact coefficient (v w) bad.1 bad.2 s fun i hi => ⟨_,(a i hi).1⟩
  simp [not_nonempty_iff_eq_empty.mp ne]

structure Transcript (Ω : Type*) where
  e : Layout
  v : Ω → Input
  z : Draw Ω E
  p : Draw Ω E
  y : Draw Ω E
  h : Ω → Lines
  g : Ω → E
  x : Ω → Point
  t : Ω → E
  beforeZ : Fixed z v
  beforeP : Fixed p v ∧ Fixed p z.get ∧ Fixed p h
  beforeY : Fixed y v ∧ Fixed y z.get ∧ Fixed y p.get ∧ Fixed y g ∧ Fixed y h
  packets : Q4Carry.Deferred 2 (fun w => operand e (v w) (z.get w) (p.get w) (y.get w) (h w))
      g (fun w => y.get w * Q4Rational.numerator (v w) (z.get w) (p.get w)) x t

def passed (a : Transcript Ω) (w : Ω) :=
  EndCheck a.e (a.v w) (a.z.get w) (a.p.get w) (a.y.get w) (a.h w) (a.x w) (a.t w) ∧
    a.g w=(a.v w).m.eval (a.z.get w)

/--
id: F5968
from: [I0786, I0784, F5895, F5965, F5966, F5967]
keywords: [conditional lookup soundness, two checkpoints, column, guarded single pole]

On the tape after both successful work trials, compose the low
histogram packets and the two polynomial tests. The 40 extra units
are 36 ordinary, one affine and three for the earlier column.
Genuine roots, transmitted scalar consistency and the common
histogram still have to be supplied to this implication.
-/
theorem lookup (a : Transcript Ω) :
    Cost (Q E) (971571199+40) (passed a)
      (fun w => stable (a.v w) → Valid (a.v w)) := by
  obtain ⟨cv,cz,cp,cg,ch⟩ := a.beforeY
  obtain ⟨dv,dz,dh⟩ := a.beforeP
  have c := certified a.e a.v a.z.get a.p.get a.g a.h a.y a.x a.t cv cz cp cg ch a.packets
  refine (c.map ?_).chain ((recover a.v a.z.get a.h a.p dv dz dh).chain
    (read a.v a.z a.h a.beforeZ))
  intro w h no
  exact ⟨h.1,fun eq => no ⟨h.2.symm.trans eq.1,eq.2⟩⟩

end
end Akita.Q4Lookup
