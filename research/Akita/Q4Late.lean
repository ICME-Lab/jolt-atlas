import Akita.Q4Ranges

/-! I0793. Five occurrence walks, one column and one earlier
polynomial value. The last seven tags enter the same scalar. -/
namespace Akita.Q4Late
open Q4Field Q4Tape Q4Nine Q4Bags Q4Select Q4Lookup Suffix Finset
open Q4Log (End)
open TreeEndpoints (proj)
open scoped Q4Field Classical
noncomputable section

variable {Ω : Type*}
def depth (j : Slab) := if j.val<3 then 26 else if j.val=3 then 25 else 23
structure Tape (Ω : Type*) where
  f : (j : Slab) → End Ω Q4Rational.Place E (depth j+2)
  t : Slab → Ω → E
  x : Draw Ω (V E 7)
  old : Ω → E

variable (b : Trial Ω) (s : Tape Ω)
def roots (j : Slab) (w : Ω) := fracOK b.d b.a w (b.q w) j
def leaf (w : Ω) (j : Slab) := Q4Log.mix (s.f j) (s.t j) (terms b.a) w
def kernel (w : Ω) :=
  Q4Histogram.labels (b.a.v w).b (coeff b.a w) (b.a.z.get w)-b.a.t w-
    b.a.y.get w*HistogramColumn.unit (Q4Carry.theta (b.a.x w))*∑ j, Q4Rational.div (b.q w j)
def poly (w : Ω) := b.a.g w-(b.a.v w).m.eval (b.a.z.get w)
def errors (w : Ω) : V E 7 := Fin.append (leaf b s w) ![kernel b w,poly b w]
def residual (w : Ω) := s.old w+AffineBatch.form (errors b s w) (s.x.get w)
def guards (w : Ω) := cover b.d b.a w ∧ ∀ j, (b.q w j).2≠0

variable (P : Ω → Prop)

def Branch (j : Slab) :=
  ∃ (c : Draw (Cut (roots b) j) E) (u : Cut (roots b) j → Q4Fraction.Twins E)
    (y : Cut (roots b) j → V E 0),
    Fixed c (terms b.a ∘ Subtype.val) ∧ Fixed c (fun w => b.q w.val j) ∧
    (∀ w, onCut (roots b) j P w → proj (c.get w) (b.q w.val j)=
      proj (c.get w) (Q4Fraction.merge (u w))) ∧
    Q4Log.Fractions (onCut (roots b) j P) (terms b.a ∘ Subtype.val) (depth j) 0
      (b.d.frac j) y u ((s.f j).pull Subtype.val) (s.t j ∘ Subtype.val)

structure Ready : Prop where
  before : Fixed s.x (errors b s)
  prior : Fixed s.x s.old
  packet : ∀ j, Branch b s P j

variable {P}

/--
id: F6190
from: [I0793, F6000, E05607]
keywords: [leaf tags, two scalar tags, five roots, column total, earlier polynomial]

Recover each of the five leaf equations, including its shift,
and identify the two scalar equations in the reader.
-/
theorem split (w : Ω) (g : guards b w) (z : errors b s w=0) :
    (∀ j, leaf b s w j=0) ∧ terminal b.a w (b.q w) ∧
      b.a.g w=(b.a.v w).m.eval (b.a.z.get w) := by
  have bits (i : Fin 2) : (![kernel b w,poly b w] : V E 2) i=0 := by
    have t := congrFun z (Fin.natAdd 5 i)
    rw [errors,Fin.append_right] at t
    exact t
  refine ⟨fun j => ?_,⟨g.2,sub_eq_zero.mp (bits 0)⟩,sub_eq_zero.mp (bits 1)⟩
  have t := congrFun z (Fin.castAdd 2 j)
  rw [errors,Fin.append_left] at t
  exact t

variable [Fintype Ω] {S : Ω → Prop}

/--
id: F6191
from: [I0793, F5911, F5912, F5996, F5997, F6185]
keywords: [occurrence descent, selected history, maximum price, five roots, fixed claim]

Select the first disputed pair before its first tag. The point,
cross terms and last scalar may all depend on the earlier history.
-/
theorem forest (r : Ready b s P)
    (ok : ∀ w, S w → P w ∧ ∀ j, leaf b s w j=0) :
    Cost (Q E) 786 S (fun w => ∀ j, roots b j w) := by
  apply maximum
  intro j
  obtain ⟨c,u,y,h,t,q,v⟩ := r.packet j
  have full := Q4Log.walk (B:=onCut (roots b) j S) v
    (fun w g => ⟨(ok w.val g).1,(ok w.val g).2 j⟩)
  exact raiseCost (Q4Branches.whole full c _ h t (fun w g => q w (ok w.val g).1))
    (by unfold depth; split_ifs <;> decide)

/--
id: F6192
from: [I0793, F6056, F6190, F6191, F6000, E05607]
keywords: [true roots, normalized column, scalar claim, one seven-entry draw]

Use the independently computed denominators from the actual
root pairs, with the guarded pole already drawn.
-/
theorem restore (r : Ready b s P)
    (ok : ∀ w, S w → P w ∧ guards b w ∧ residual b s w=0) :
    Cost (Q E) 787 S (fun w => s.old w=0 ∧ passed b.a w) := by
  let T := fun w => S w ∧ s.old w=0 ∧ errors b s w=0
  have e : Cost (Q E) 1 S T := Q4Merge.keep
    (Q4Merge.tags s.x s.old (errors b s) r.prior r.before) (fun w h => (ok w h).2.2)
  have h (w) (v : T w) := split b s w (ok w v.1).2.1 v.2.2
  apply e.chain (k:=786)
  apply (forest b s r (S:=T) fun w v => ⟨(ok w v.1).1,(h w v).1⟩).map
  intro w v bad
  exact ⟨v,fun g => bad ⟨v.2.1,late _ _ _ _ (ok w v.1).2.1.1 (h w v).2.1 (h w v).2.2 g⟩⟩

/--
id: F6193
from: [I0793, I0784, F6192, F5968, F5895]
keywords: [late lookup, preexisting scalar, stable labels, conditional implication]

The status of early labels remains in the conclusion explicitly.
No early range conclusion enters this proof.
-/
theorem cost (r : Ready b s P)
    (ok : ∀ w, S w → P w ∧ guards b w ∧ residual b s w=0) :
    Cost (Q E) 971572026 S (fun w => s.old w=0 ∧
      (stable (b.a.v w) → Q4Histogram.Valid (b.a.v w))) := by
  apply (restore b s r ok).chain (k:=971571199+40)
  exact (lookup b.a).map fun _ h bad => ⟨h.2,fun z => bad ⟨h.1,z⟩⟩

end
end Akita.Q4Late
