import Akita.Q4RangeRead

/-! I0820. Guarded pole, column and five occurrence trees. -/
namespace Akita.Q4LookupFlow
open Q4Field Q4Program Q4Question Q4Histogram Q4Rational Q4Column Q4Bags
  Q4Guarded Q4ForestCost Q4Interval EntryPrices RowCheck Suffix Finset
open scoped Q4Field
noncomputable section

abbrev Grid := Row 8 → Row 18 → Base
abbrev Low := Row 8 → E
structure Start where
  e : Q4Column.Layout
  z : E
  g : E
structure Data where
  v : Input
  grid : Grid
  old : E
structure Out where
  p : E
  a : E
  u : Q4Ordinary.Out 18
  m : Low
  q : Fractions
  f : Fracs
  tag : V E 7

def source (i : Start) (d : Data) :=
  Q4Limbs.lines i.e ⟨d.grid,0,0⟩
def queryAt (d : Data) (y : Out) : Q4High.Hist := ⟨d.grid,y.u.1,y.m⟩

/--
id: F6909
from: [I0820, F6224, F6225]
keywords: [histogram grid, low reports, point independence, source identity]

The early analytical histogram equals the one used in the final
opening for arbitrary low reports at any point.
-/
theorem lines (i : Start) (d : Data) (y : Out) :
    source i d=Q4Limbs.lines i.e (queryAt d y) := rfl

def tables (i : Start) (d : Data) (p : E) (x : Point) :=
  entry d.v i.z p (Q4Carry.theta x) (spread i.e (source i d) x)
def leaf (e : Place → E × E) (f : Fracs) (j : Slab) :=
  project (Q4Fraction.shifted (e ∘ Q4Forest.slice j ∘ nat) (f j).shift) (fx f j)-(f j).line
def errors (i : Start) (d : Data) (p a : E) (u : Q4Ordinary.Out 18)
    (q : Fractions) (f : Fracs) : V E 7 :=
  let k := labels d.v.b (spread i.e (source i d) u.1) i.z-u.2-
    a*HistogramColumn.unit (Q4Carry.theta u.1)*∑ j, Q4Rational.div (q j)
  Fin.append (leaf (tables i d p u.1) f) ![k,i.g-d.v.m.eval i.z]
def diff (i : Start) (d : Data) (y : Out) := errors i d y.p y.a y.u y.q y.f
def residual (i : Start) (d : Data) (y : Out) := d.old+AffineBatch.form (diff i d y) y.tag

def script := draw (Work × E) 232 :: draw E 1 ::
  (Q4Ordinary.script 2 18 ++ (post Low :: post Fractions :: (Q4ForestCost.late ++ [draw (V E 7) 1])))

variable {W : Type} {b : Book} {w : W}
def run (i : Start) (d : W → Data) : Flow W Out script :=
  ask 232 (fun w => Match (d w).v i.z (source i (d w)))
    (fun w (t : Work × E) => t.1 ∈ pass 22 ∧ Pole (d w).v i.z (source i (d w)) t.2)
    fun t => .gate (t.1 ∈ pass 22) <|
  ask 1 (fun w => i.g=labels (d w).v.b (source i (d w)) i.z ∧
      numerator (d w).v i.z t.2=query (d w).v.b (source i (d w)) t.2)
    (fun w a => i.g+a*numerator (d w).v i.z t.2=
      labels (d w).v.b (source i (d w)) i.z+a*query (d w).v.b (source i (d w)) t.2)
    fun a =>
  bind (Q4Ordinary.run 2 18
    (fun w => operand i.e (d w).v i.z t.2 a (source i (d w))) i.g
    (fun w => a*numerator (d w).v i.z t.2)) fun u =>
  send fun m : Low =>
  send fun q : Fractions =>
  .gate (∀ j, (q j).2≠0) <|
  bind (frac (fun w => tables i (d w) t.2 u.1) q) fun f =>
  liftOut (Out.mk t.2 a u m q f)
    (Q4TagFlow.tags (fun w => (d w).old) (fun w => errors i (d w) t.2 a u q f))

structure Path (b : Book) (i : Start) (d : Data) (y : Out) : Prop where
  guard : ∃ t, Q4Bridge.later (b:=b) d.v i.z t (source i d) y.p
  separate : Seen b 1 (i.g=labels d.v.b (source i d) i.z ∧
      numerator d.v i.z y.p=query d.v.b (source i d) y.p)
    (fun a => i.g+a*numerator d.v i.z y.p=
      labels d.v.b (source i d) i.z+a*query d.v.b (source i d) y.p) y.a
  column : Q4Rounds.Deferred b 2 (operand i.e d.v i.z y.p y.a (source i d))
    i.g (y.a*numerator d.v i.z y.p) y.u.1 y.u.2
  denom : ∀ j, (y.q j).2≠0
  forest : ∀ j, Q4RationalWalk.Tree b (tables i d y.p y.u.1) (Q4Forest.trees j)
    (y.q j) (Q4Forest.slice j ∘ nat) (fx y.f j) (y.f j).line (y.f j).shift
  tag : Seen b 1 (d.old=0 ∧ diff i d y=0)
    (fun a => d.old+AffineBatch.form (diff i d y) a=0) y.tag

/--
id: F6910
from: [I0820, F6533, F6534, F6535, F6872, F6873, F6874, F6875, F6879, F6897, F6900, F6909]
keywords: [late checkpoint, guarded lookup, deferred pole product, seven endpoints]

One late computation supplies all questions through the seven
tags and the public denominator checks. The late low reports are
unrestricted throughout this deduction.
-/
theorem path {d : W → Data} {i : Start} {y : Out}
    (r : Gives b w (run i d) y) : Path b i (d w) y := by
  obtain ⟨t,k,e⟩ := asked r
  obtain ⟨a,j,h⟩ := asked e.2
  obtain ⟨u,z,l⟩ := cut h
  obtain ⟨m,g⟩ := sent l
  obtain ⟨q,c⟩ := sent g
  obtain ⟨f,v,last⟩ := cut c.2
  obtain ⟨s,rho,rfl⟩ := output last
  have packet := Q4Ordinary.deferred z
  have trees := Q4ForestCost.fractions v
  have tag := Q4TagFlow.affine rho
  exact ⟨⟨t.1,e.1,k⟩,j,packet,c.1,trees,tag⟩

/--
id: F6911
from: [I0820, F6871, F6881, F6898, F6910]
keywords: [late lookup price, verification allowance, five fraction roots]

Include the guarded pole, its separator, the column packets and
the joint terminal tag.
-/
theorem debit : bill script=3986 := by
  rw [script,bill,bill,Q4Program.add,Q4Ordinary.debit,bill,bill,Q4Program.add,
    Q4ForestCost.debit.2.2.1,bill,bill]
  rfl

end
end Akita.Q4LookupFlow
