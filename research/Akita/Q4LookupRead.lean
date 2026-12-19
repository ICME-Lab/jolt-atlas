import Akita.Q4RangeDirect

/-! I0820. Identify the late segment of the existing equations
using the fields of the public lookup and delayed probe. -/
namespace Akita.Q4LookupRead
open Q4Field Q4Question Q4Program Q4LookupFlow Q4ForestCost Q4Nine Q4Bags Q4Interval
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {W : Type} {b : Book} {w : W} {v : Trial Ω}
  {t : Q4Late.Tape Ω} {a : Ω} {i : Start} {d : W → Data} {y : Out}

structure Fields (v : Trial Ω) (t : Q4Late.Tape Ω) (a : Ω)
    (i : Start) (d : Data) (y : Out) : Prop where
  order : v.d=Q4Forest.layout
  layout : v.a.e=i.e
  input : v.a.v a=d.v
  column : v.a.z.get a=i.z
  total : v.a.g a=i.g
  lines : v.a.h a=source i d
  old : t.old a=d.old
  pole : v.a.p.get a=y.p
  eta : v.a.y.get a=y.a
  point : v.a.x a=y.u.1
  terminal : v.a.t a=y.u.2
  pair : v.q a=y.q
  index : ∀ j, (t.f j).index=Q4Forest.slice j ∘ nat
  x : ∀ j, (t.f j).x a=fx y.f j
  line : ∀ j, (t.f j).line a=(y.f j).line
  shift : ∀ j, t.t j a=(y.f j).shift
  tag : t.x.get a=y.tag

/--
id: F6920
from: [I0820, F6534, F6909, F6910]
keywords: [true column, late fields, original questions, arbitrary reports]

Field identification yields the guarded pole and all 18 packets.
-/
theorem column (r : Gives b w (run i d) y) (f : Fields v t a i (d w) y) :
    Q4AfterColumn.Column v.a a b := by
  have p := path r
  constructor
  · rw [f.input,f.column,f.lines,f.pole]
    exact p.guard
  · unfold Q4AfterColumn.sep
    rw [f.input,f.column,f.lines,f.total,f.pole,f.eta]
    exact p.separate
  rw [f.layout,f.input,f.column,f.pole,f.eta,f.lines,f.total,f.point,f.terminal]
  exact p.column

/--
id: F6921
from: [I0820, F6535, F6910, F6920]
keywords: [lookup field attachment, fraction roots, seven errors, preceding scalar]

The five roots, seven-tag question and carried scalar agree with
the old cut equations. Only field identities enter the attachment.
-/
theorem stage (r : Gives b w (run i d) y) (f : Fields v t a i (d w) y) :
    Q4AfterColumn.Stage a b v t ∧ (∀ j, (v.q a j).2≠0) ∧
      Q4Late.residual v t a=residual i (d w) y := by
  have p := path r
  have terms : Q4Bags.terms v.a a=tables i (d w) y.p y.u.1 := by
    rw [Q4Bags.terms,coeff,f.input,f.column,f.pole,f.point,f.layout,f.lines]
    rfl
  have line : Q4Late.leaf v t a=leaf (tables i (d w) y.p y.u.1) y.f := by
    funext j
    rw [Q4Late.leaf,Q4Log.mix,terms,f.index,f.shift,f.x,f.line]
    rfl
  have e : Q4Late.errors v t a=diff i (d w) y := by
    simp only [Q4Late.errors,line,Q4Late.poly,Q4Late.kernel,coeff,f.input,f.column,f.total,f.point,
      f.layout,f.lines,f.terminal,f.eta,f.pair]
    rfl
  refine ⟨⟨column r f,?_,?_⟩,?_,?_⟩
  · intro j
    rw [Q4AfterColumn.Tree,terms,f.order,f.pair,f.index,f.x,f.line,f.shift]
    exact p.forest j
  · rw [e,f.old,f.tag]
    exact p.tag
  · rw [f.pair]
    exact p.denom
  rw [Q4Late.residual,e,f.old,f.tag]
  rfl

/--
id: F6922
from: [I0820, F6224, F6909, F6920]
keywords: [histogram opening, submitted low point, late grid, header connection]

The point, all low reports and decoded histogram refer to a
single grid and layout. There is no equality to trueLow here.
-/
theorem hist {k : ℕ} {I : Type} {s : Q4Bill.Lane k Ω I}
    (f : Fields s.b.r.b s.b.col a i (d w) y) (q : s.q.hist a=queryAt (d w) y) :
    Q4End.hist s a := by
  rw [Q4End.hist,q,f.point,f.lines,f.layout]
  exact ⟨rfl,lines i (d w) y⟩

/--
id: F6923
from: [I0820, F6541, F6903, F6908, F6918]
keywords: [recoded late question, count fields, table identity, direct probe]

The two delayed entries refer to the earlier count endpoints.
Their interpretation does not require a true word claim.
-/
theorem probe {k : ℕ} {s : Q4Body.Lane k Ω} {u : Q4LastTag.Changes Ω}
    {j : W → Q4Words.Source} {e : W → Q4Early.Data} {g : W → E}
    {x : Q4RangeFlow.Out 2} {o : Q4RangeFlow.Header} {z : Q4LastTag.Fresh}
    (r : Gives b w (Q4RangeDirect.probe j e x g) z)
    (f : Q4RangeRead.Fields s.r.b s.range a (j w) o x)
    (f₁ : Q4LastTag.data s a=e w) (f₂ : u.old a=g w) (f₃ : u.finish.get a=z) :
    Q4AtOpen.last a b s u := by
  have h := Q4TagFlow.joint r
  have eq : Q4LastTag.rows s a=Q4RangeDirect.rows (j w) (e w) x := by
    funext l y
    cases l with
    | inl l =>
      rw [Q4LastTag.rows,Q4First.digit,Q4Log.diff,Q4First.factors,
        f.src,f.poles,f.cl,f.ci,f.cx]
      rfl
    | inr l => rw [Q4LastTag.rows,f.src,f₁,Q4RangeDirect.rows]
  rw [Q4AtOpen.last,eq,f₂,f₃]
  exact h

end
end Akita.Q4LookupRead
