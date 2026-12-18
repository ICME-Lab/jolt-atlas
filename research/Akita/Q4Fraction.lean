import Akita.Q4Tags

/-! I0786. Concrete fraction descent. Project the merged vector at
interior nodes. At the leaves project each child first. -/
namespace Akita.Q4Fraction
open Q4Tape Q4Sweep Q4Cube Q4Tags Suffix RowCheck EntryPrices Finset
open Q4Siblings (Scalar Sides halves halves_eq)
open CommonSquares (plane)
open TreeEndpoints (proj join)
noncomputable section
variable {F : Type} [Field F] {Ω : Type*} {n : ℕ}
abbrev Pair (F : Type) (n : ℕ) := Vec F (Row n)
abbrev Twins (F : Type) := Vec F Bool

def first (a : Pair F n) : Scalar F n := fun i => (a i).1
def second (a : Pair F n) : Scalar F n := fun i => (a i).2
def prior (a : Pair F (n+1)) : Pair F n :=
  fun i => join (a (Fin.cons false i)) (a (Fin.cons true i))
def cross (a : Pair F (n+1)) := Q4Siblings.parent (first a)
def children (a : Pair F (n+1)) (x : V F n) : Twins F :=
  fun i => (Q4Siblings.read (first a) x i,Q4Siblings.read (second a) x i)
def merge (v : Twins F) := join (v false) (v true)
def operand (a : Pair F (n+1)) (r : F) : Fn F n :=
  fun x => proj r (merge (children a x))
def shifted (a : Pair F n) (r : F) : Scalar F n := fun i => (a i).2+r*(a i).1

/--
id: F5979
from: [I0786, F0718, F5944, F5945, F5947, F5948, F5972]
keywords: [fraction tree, degree two, projection after merge, inherited sibling]

The actual numerator and denominator merge yields a quadratic
operand. Its Boolean restriction is the tagged parent.
-/
theorem interior (a : Pair F (n+2)) (r : F) (s : V F n) :
    Low 2 (n+1) (operand a r) ∧
    ∀ i, halves (operand a r) s i=proj r (children (prior a) s i) := by
  have small (p : Bool) (b : Scalar F (n+2)) :
      Low 1 (n+1) (fun x => Q4Siblings.read b x p) := mle (plane b p)
  have eq : halves (operand a r) s =
      Q4Siblings.read (fun i => proj r (prior a i)) s := by
    apply halves_eq
    intro i
    simp only [operand,merge,children,Q4Siblings.read,vertex,first,second,plane,prior]
  refine ⟨?_,fun i => ?_⟩
  · exact (((small false (first a)).mul (small true (second a))).add
      ((small false (second a)).mul (small true (first a)))).add
      ((constant r).mul ((small false (second a)).mul (small true (second a))))
  rw [eq]
  simp only [proj,children,Q4Siblings.read,first,second,plane,project,mul_sum,
    ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  ring

/--
id: F5980
from: [I0786, F5567, F5972, F5973]
keywords: [scalar fraction leaf, projection before merge, quadratic cross term, child product]

Projecting the leaves first gives a scalar tree gate with the
denominator as constant term, the numerator at degree one and
the projected sum of products at degree two.
-/
theorem edge (a : Pair F (n+2)) (r : F) (s : V F n) (i : Bool) :
    Q4Siblings.read (Q4Siblings.parent (shifted a r)) s i=
      form (children (prior a) s i).swap (Q4Siblings.read (cross a) s i) r := by
  simp only [form,Prod.fst_swap,Prod.snd_swap,children,first,second,Q4Siblings.read,plane,
    project,cross,Q4Siblings.parent,shifted,prior,TreeEndpoints.join,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  ring

variable [Fintype Ω] [Fintype F] [DecidableEq F]

/--
id: F5981
from: [I0786, F5959, F5894]
keywords: [fraction root, first tag, fixed claim, fresh siblings]

A root is projected before the first two children are reported.
Only the true children need to be fixed at that time.
-/
theorem root (c : Draw Ω F) (claim truth : Ω → F × F) (v : Ω → Twins F)
    (oc : Fixed c claim) (ot : Fixed c truth) :
    Cost (Q F) 1 (fun w => proj (c.get w) (claim w)=proj (c.get w) (merge (v w)) ∧
      merge (v w)=truth w) (fun w => claim w=truth w) := by
  apply (Q4Carry.affine c (fun w => (claim w).1) (fun w => (claim w).2)
    (fun w => (truth w).1) (fun w => (truth w).2)
    (fun w a => congrArg Prod.fst (oc w a)) (fun w a => congrArg Prod.snd (oc w a))
    (fun w a => congrArg Prod.fst (ot w a)) (fun w a => congrArg Prod.snd (ot w a))).map
  rintro w ⟨e,p⟩ bad
  rw [p] at e
  exact ⟨e,fun h => bad (Prod.ext h.1 h.2)⟩

/--
id: F5982
from: [I0786, F5971, F5977, F5979, F5895]
keywords: [interior layer, fraction reduction, fixed parents, two child cells]

Combine the actual wire update, the quadratic operand, the
terminal check and a single tag across both inherited pairs.
-/
theorem layer (c : Draw Ω F) (a : Ω → Pair F (n+2)) (s : Ω → V F n)
    (u v : Ω → Twins F) (x : Ω → V F (n+1)) (l h : Ω → F)
    (oa : Fixed c a) (os : Fixed c s) (ou : Fixed c u)
    (wire : Wire (fun w => operand (a w) (c.get w)) s
      (fun w => proj (c.get w) (u w false)) (fun w => proj (c.get w) (u w true)) x l h) :
    Cost (Q F) ((n+1)*2+1)
      (fun w => l w=h w*proj (c.get w) (merge (v w)) ∧ v w=children (a w) (x w))
      (fun w => u w=children (prior (a w)) (s w)) := by
  refine Cost.chain ?_ (ordinary c u (fun w => children (prior (a w)) (s w))
    ou (fun w r => by dsimp only; rw [oa,os]))
  apply (wire.cost fun w => (interior (a w) (c.get w) (s w)).1).map
  rintro w ⟨e,r⟩ bad
  refine ⟨by rw [e,r]; rfl,fun g => bad fun i => ?_⟩
  rw [← (interior _ _ _).2 i]
  cases i
  · exact g.1
  · exact g.2

/--
id: F5983
from: [I0786, I0749, F5975, F5978, F5980, F5895]
keywords: [last fraction layer, two scalar children, adaptive cross, shift, primary coordinates]

Bind the two scalar leaves to the genuine shifted polynomial.
There is only one extra charge of two for the two cross terms.
-/
theorem finalLayer (c : Draw Ω F) (a : Ω → Pair F (n+2)) (s : Ω → V F n)
    (u : Ω → Twins F) (k v : Ω → Sides F) (x : Ω → V F (n+1)) (l h : Ω → F)
    (oa : Fixed c a) (os : Fixed c s) (ou : Fixed c u) (ok : Fixed c k)
    (wire : Wire (fun w => Q4Siblings.operand (shifted (a w) (c.get w))) s
      (fun w => form (u w false).swap (k w false) (c.get w))
      (fun w => form (u w true).swap (k w true) (c.get w)) x l h) :
    Cost (Q F) ((n+1)*2+2)
      (fun w => l w=h w*(v w false*v w true) ∧
        v w=Q4Siblings.read (shifted (a w) (c.get w)) (x w))
      (fun w => u w=children (prior (a w)) (s w)) := by
  refine Cost.chain ?_ (last c u (fun w => children (prior (a w)) (s w)) k
    (fun w => Q4Siblings.read (cross (a w)) (s w)) ou
    (fun w r => by dsimp only; rw [oa,os]) ok (fun w r => by dsimp only; rw [oa,os]))
  apply (Q4Siblings.layer (fun w => shifted (a w) (c.get w)) s
    (fun w i => form (u w i).swap (k w i) (c.get w)) v x l h wire).map
  intro w e bad
  exact ⟨e,fun g => bad (fun i => (congrFun g i).trans (edge _ _ _ i))⟩

end
end Akita.Q4Fraction
