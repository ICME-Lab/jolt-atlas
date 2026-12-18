import Akita.Q4Bags
import Akita.Q4Select

/-! I0786. Select the first disputed root, then check the outer
equations on the original unconditioned tape. -/
namespace Akita.Q4Nine
open Q4Tape Q4Trees Q4Bags Q4Words Q4Field Q4Lookup RowCheck Suffix
open Q4Path (Forest Path)
open Q4Siblings (Scalar Sides)
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {F : Type} [Field F]

inductive Certified (F : Type) [Field F] (P : Ω → Prop) : (Ω → Prop) → Prop
  | word (a : Forest Site 1) (e : Ω → Site → F)
      (s : Ω → V F 0) (u : Ω → Sides F) (r : Path P e 29 0 a s u) :
      Certified F P (fun w => u w false*u w true=
        ((Q4Rational.leaves (Q4Path.root a)).map (e w)).prod)
  | count (k : ℕ) (depth : k=16 ∨ k=20)
      (x : Draw Ω (V F 5)) (a : Forest Bin 6) (e : Ω → Bin → F)
      (u : Ω → Scalar F 6) (oe : Fixed x e) (ou : Fixed x u)
      (path : Path P e k 5 a x.get (fun w => Q4Siblings.read (u w) (x.get w))) :
      Certified F P (fun w => u w=Q4Path.reduce (e w) a)
  | frac (k : ℕ) (depth : k=26 ∨ k=25 ∨ k=23)
      (a : Forest Q4Rational.Place 1) (e : Ω → Q4Rational.Place → F × F)
      (s : Ω → V F 0) (u : Ω → Q4Fraction.Twins F)
      (r : Q4Branches.Walk P e k 0 a s u)
      (c : Draw Ω F) (claim : Ω → F × F) (oe : Fixed c e) (oc : Fixed c claim)
      (checked : ∀ w, P w → TreeEndpoints.proj (c.get w) (claim w)=
        TreeEndpoints.proj (c.get w) (Q4Fraction.merge (u w))) :
      Certified F P (fun w => claim w=PairedTrees.reduce (e w) (Q4Path.root a))

structure Trial (Ω : Type*) where
  d : Layout
  z : Ω → Source
  r : Draw Ω (E × E)
  fixed : Fixed r z
  p : Ω → WordPair
  u : Ω → Tensor
  a : Transcript Ω
  q : Ω → Fractions

def rights (b : Trial Ω) : Fin 9 → Ω → Prop :=
  Fin.cons (fun w => wordOK b.d (b.z w) (b.r.get w) (b.p w) false)
  (Fin.cons (fun w => wordOK b.d (b.z w) (b.r.get w) (b.p w) true)
  (Fin.cons (fun w => countOK b.d (b.z w) (b.r.get w) (b.u w) false)
  (Fin.cons (fun w => countOK b.d (b.z w) (b.r.get w) (b.u w) true)
  (fun j w => fracOK b.d b.a w (b.q w) j))))

def tests (b : Trial Ω) (w : Ω) :=
  checked b.d (b.z w) (b.r.get w) (b.p w) (b.u w) ∧
  cover b.d b.a w ∧ terminal b.a w (b.q w) ∧
  b.a.g w=(b.a.v w).m.eval (b.a.z.get w)

def success (b : Trial Ω) (w : Ω) :=
  passes (b.z w) (b.r.get w) ∧ passed b.a w
def result (b : Trial Ω) (w : Ω) :=
  valid (b.z w) ∧ (stable (b.a.v w) → Q4Histogram.Valid (b.a.v w))

variable {P R : Ω → Prop}

/--
id: F6001
from: [I0786, F5912, F5989, F5992, F5996, F5997, F5909]
keywords: [certified walk, largest charge, actual packets, accepted leaf]

The only depth choices are those of the four range trees and
the five occurrence slabs. Each uses its true leaf source.
-/
theorem Certified.cost [Fintype Ω] [Fintype F] [DecidableEq F] (u : Certified F P R) :
    Cost (Q F) 871 P R := by
  cases u with
  | word a e s u r => exact Q4Select.raiseCost (Q4Path.words r) (by decide)
  | count k depth x a e u oe ou path =>
    apply Q4Select.raiseCost (Q4Split.count x a e u oe ou path)
    rcases depth with rfl|rfl <;> decide
  | frac k depth a e s u r c claim oe oc checked =>
    apply Q4Select.raiseCost (Q4Branches.whole r c claim oe oc checked)
    rcases depth with rfl|rfl|rfl <;> decide

/--
id: F6002
from: [I0786, F5999, F6000]
keywords: [nine root equations, conditional implication, exact column, word products]

Root equality simultaneously supplies the inputs to both polynomial
comparisons without asserting any independence between their tests.
-/
theorem complete (b : Trial Ω) (w : Ω) (ok : tests b w) (roots : ∀ i, rights b i w) :
    success b w := by
  refine ⟨early _ _ _ _ _ ok.1 ?_ ?_,late _ _ _ _ ok.2.1 ok.2.2.1 ok.2.2.2 ?_⟩
  · rintro (_|_)
    · exact roots 0
    · exact roots 1
  · rintro (_|_)
    · exact roots 2
    · exact roots 3
  · intro i
    exact roots i.succ.succ.succ.succ

variable [Fintype Ω]

def Walks (b : Trial Ω) (P : Ω → Prop) :=
  ∀ i, Certified E (Q4Select.onCut (rights b) i P)
    (Q4Select.onCut (rights b) i (rights b i))

/--
id: F6003
from: [I0786, F5911, F6001, F6002, F5894]
keywords: [adaptive forest, stop on first false root, all nine walks, actual operands]

Price the first false claim on the subtype determined before its
descent. Rejected continuations remain in that subtype. The premise
includes genuine scalar terminal equations on the event P.
-/
theorem forest (b : Trial Ω) (checked : ∀ w, P w → tests b w) (h : Walks b P) :
    Cost (Q E) 871 P (success b) := by
  have t := Q4Select.maximum (p:=P) (r:=rights b) fun i => (h i).cost
  exact t.map fun w a z => ⟨a,fun x => z (complete b w (checked w a) x)⟩

/--
id: F6004
from: [I0786, I0784, F5895, F5896, F5924, F5968, F6003]
keywords: [guarded poles, adaptive forest, complete range, histogram, first false root, tape]

Composition from the genuine terminal equations and actual
walks through the range and lookup comparisons. The source of
all virtual words must precede the early draw. Functional labels
are a premise of the second conclusion and are not inferred from
an unverified prior choice of virtual words.
-/
theorem certify (b : Trial Ω) (checked : ∀ w, P w → tests b w) (h : Walks b P) :
    Cost (Q E) 3119055758 P (result b) := by
  have a : Early (success b) (fun w => valid (b.z w)) := by
    refine ⟨b.r,fun w => ⟨b.z w,fun v => ⟨?_,?_⟩⟩⟩
    · intro m
      have t := m.1
      rw [b.fixed,b.r.read] at t
      exact t
    · intro u
      rw [b.fixed]
      exact u
  exact (forest b checked h).chain (a.cost.both ((lookup b.a).map
    fun _ p t => ⟨p.2,t⟩))

end
end Akita.Q4Nine
