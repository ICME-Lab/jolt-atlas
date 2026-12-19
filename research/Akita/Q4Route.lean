import Akita.Q4Contract

/-! I0794. Recover the row claim from the single projected
operand d and the last column check, retaining the scalar. -/
namespace Akita.Q4Route
open Q4Field Q4Matrix Q4Tape Q4Carry Q4Cube Suffix EntryPrices Finset
open scoped Q4Field
noncomputable section

structure Tape (Ω : Type*) (I : Type) where
  m : Ω → Data I
  old : Ω → E
  goal : Ω → E
  x : Ω → RowPt
  t : Ω → E
  u : Ω → ActPt
  c : Ω → E
  d : Ω → E
  l : Draw Ω E
  y : Ω → ColPt
  g : Ω → E
  gamma : Draw Ω E

variable {Ω : Type*} {I : Type} [Fintype I] (s : Tape Ω I)

def L (w : Ω) := linear (s.m w) (s.x w)
def X (w : Ω) := project (up (s.m w) (s.x w)) (s.u w)
def Y (w : Ω) := Q4Contract.directSum (s.m w) (s.x w) (s.u w)
def Z (w : Ω) := project (out (s.m w) (s.x w)) (s.u w)
def col (w : Ω) := columns (s.m w) (s.x w) (s.u w) (s.d w) (s.l.get w)
def announced (w : Ω) := s.c w+s.l.get w*s.d w
def price (w : Ω) := s.d w*Y s w
def last (w : Ω) := col s w (s.y w)+theta (s.y w)*price s w
def residual (w : Ω) := s.old w-s.goal w+s.gamma.get w*(s.g w-last s w)
def opened (w : Ω) := s.old w-Q4Contract.initial (s.m w)

structure Packet : Prop where
  row : Q4Run.Run 3 (fun w => rows (s.m w)) s.goal s.x s.t
  act : Deferred 2 (fun w => active (s.m w) (s.x w)) s.t (fun w => -L s w) s.u s.c
  left : Fixed s.l s.m ∧ Fixed s.l s.x ∧ Fixed s.l s.u
  tags : Fixed s.l s.c ∧ Fixed s.l s.d
  tail : Deferred 2 (col s) (announced s) (fun w => -price s w) s.y s.g
  fc : Fixed s.gamma (fun w => s.old w-s.goal w)
  fg : Fixed s.gamma (fun w => s.g w-last s w)

variable [Fintype Ω]

/--
id: F6211
from: [I0794, F4387, F4388, F5959]
keywords: [fixed last column, scalar residual, gamma, four logical openings]

Once both terms are fixed the column error and all earlier
charges separate in one check. The previous charge includes
the negative of the posted matrix sum.
-/
theorem final (r : Packet s) :
    Cost (Q E) 1 (fun w => residual s w=0)
      (fun w => s.old w=s.goal w ∧ s.g w=last s w) := by
  apply (Q4Carry.affine s.gamma _ _ (fun _ => 0) (fun _ => 0) r.fc r.fg
    (fun _ _ => rfl) (fun _ _ => rfl)).map
  exact fun _ h bad => ⟨by rw [mul_zero,add_zero]; exact h,
    fun t => bad ⟨sub_eq_zero.mp t.1,sub_eq_zero.mp t.2⟩⟩

/--
id: F6212
from: [I0794, F4381, F5892, F6209, F6210]
keywords: [projected factor, two independent discrepancies, lambda, scalar]

The actual projection test works with every earlier linear term.
The value d must precede the multiplier.
-/
theorem tag (r : Packet s) :
    Cost (Q E) 1
      (fun w => announced s w+ -price s w=total (col s w))
      (fun w => s.c w+theta (s.u w)*(-L s w)=active (s.m w) (s.x w) (s.u w)) := by
  obtain ⟨m,x,u⟩ := r.left
  obtain ⟨c,d⟩ := r.tags
  apply scalar s.l
  intro w v hit
  have e (a) (h : a ∈ v) : s.c w+a*s.d w=
      theta (s.u w)*L s w+s.d w*X s w+a*Z s w+s.d w*Y s w := by
    have k := (hit a h).1
    unfold announced price Y col at k
    rw [c,s.l.read,d,m,x,u,Q4Contract.columns] at k
    unfold L X Y Z
    exact eq_add_of_add_neg_eq k
  apply card_le_one.mpr
  intro a ha b hb
  refine MatrixTerminal.projected _ _ _ _ _ _ _ _ _ (.inl ?_) (e a ha) (e b hb)
  intro f
  apply (hit a ha).2
  rw [m,x,u,c,Q4Contract.active]
  unfold X Y Z at f
  rw [f]
  unfold L
  rw [m,x]
  ring

/--
id: F6213
from: [I0794, F5958, F6205, F6212]
keywords: [column check, direct Value, 21 quadratic rounds, last corner]

The column start is reduced after subtracting the contribution
of the second delay. This costs 42 plus one for the projection.
-/
theorem column (r : Packet s) :
    Cost (Q E) 43 (fun w => s.g w=last s w)
      (fun w => s.c w+theta (s.u w)*(-L s w)=active (s.m w) (s.x w) (s.u w)) := by
  have t := r.tail.cost fun _ => quadratic _ _ _ _ _
  apply Cost.chain _ (tag s r) (d:=42)
  apply t.map
  intro w h bad
  refine ⟨?_,bad⟩
  rw [h,last,mul_neg,add_neg_cancel_right]

/--
id: F6214
from: [I0794, F5954, F5958, F6203, F6204, F6206]
keywords: [linear delay, active pairs, cubic rows, 47 units]

The first delay carries the full linear contribution through
the ten quadratic rounds before restoring the cubic claim.
-/
theorem earlier (r : Packet s) :
    Cost (Q E) 47
      (fun w => s.c w+theta (s.u w)*(-L s w)=active (s.m w) (s.x w) (s.u w))
      (fun w => s.goal w=Q4Contract.initial (s.m w)) := by
  apply (r.act.cost fun _ => (pair _ _).1).chain (k:=27)
  apply (r.row.cost fun _ => cubic _).map
  intro w q bad
  rw [(pair _ _).2] at q
  unfold L at q
  exact ⟨by rw [rows]; linear_combination q,fun t => bad (t.trans (Q4Contract.start _))⟩

/--
id: F6215
from: [I0794, F6211, F6213, F6214, F5986]
keywords: [matrix lane, four segments, both delays, adaptive messages, 91 units]

Price the matrix component from the true final contraction.
The four logical segment evaluations have to come from the
same physical source with the registered edits applied.
-/
theorem cost (r : Packet s) :
    Cost (Q E) 91 (fun w => residual s w=0) (fun w => opened s w=0) := by
  have t := (column s r).chain (earlier s r)
  apply (final s r).chain (k:=90)
  exact t.map fun _ h n => ⟨h.2,fun f => n (sub_eq_zero.mpr (h.1.trans f))⟩

end
end Akita.Q4Route
