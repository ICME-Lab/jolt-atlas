import Akita.Q4Split

/-! I0786. An entire fraction walk, from a pair of root claims down
to a scalar linear obligation at the occurrence point. -/
namespace Akita.Q4Branches
open Q4Tape Q4Sweep Q4Fraction Q4Tags Suffix RowCheck EntryPrices
open Q4Path (Forest grow single)
open Q4Siblings (Scalar Sides Mixed)
open TreeEndpoints (proj)
noncomputable section
variable {F I : Type} [Field F] {Ω : Type*} {k n : ℕ}

def values (e : I → F × F) (a : Forest I n) : Pair F n :=
  fun i => PairedTrees.reduce e (a i)
def fee : ℕ → ℕ → ℕ
  | 0,n => 1+((n+1)*2+2)
  | k+1,n => fee k (n+1)+((n+1)*2+1)

/--
id: F5993
from: [I0786, F0754, F5979]
keywords: [fraction tree, pairing, exact numerator, exact denominator]

The vector entering a weighted layer is a tree of the same shape
as the forest used to interpret the rational kernel.
-/
theorem combine (e : I → F × F) (a : Forest I (n+1)) :
    prior (values e a)=values e (grow a) := rfl

/--
id: F5994
from: [I0786, F5985, F5993]
keywords: [true root, both children, projection at depth zero]

The first two children when correct merge to the full rational pair.
-/
theorem node (e : I → F × F) (a : Forest I 1) (s : V F 0) :
    merge (children (values e a) s)=PairedTrees.reduce e (Q4Path.root a) := by
  simp only [merge,children,Q4Path.empty,Q4Fraction.first,second,values,Q4Path.root,grow,PairedTrees.reduce]

variable (P : Ω → Prop) (e : Ω → I → F × F)

inductive Walk : (k n : ℕ) → Forest I (n+1) → (Ω → V F n) → (Ω → Twins F) → Prop
  | endLayer {n : ℕ} (p : Row (n+2) → I) (s : Ω → V F n)
      (u : Ω → Twins F) (k v : Ω → Sides F) (x : Ω → V F (n+1)) (l h : Ω → F)
      (t c : Draw Ω F) (oe : Fixed t e) (os : Fixed t s) (ou : Fixed t u) (ok : Fixed t k)
      (sealed : Fixed c e) (ot : Fixed c t.get) (ox : Fixed c x) (ov : Fixed c v)
      (wire : Wire (fun w => Q4Siblings.operand (shifted (e w ∘ p) (t.get w))) s
        (fun w => form (u w false).swap (k w false) (t.get w))
        (fun w => form (u w true).swap (k w true) (t.get w)) x l h)
      (checked : ∀ w, P w → l w=h w*(v w false*v w true))
      (finish : ∀ w, P w → Mixed (c.get w) (v w)=
        project (shifted (e w ∘ p) (t.get w)) (Fin.cons (c.get w) (x w))) :
      Walk 0 n (grow (single p)) s u
  | up {n k : ℕ} (a : Forest I (n+2)) (s : Ω → V F n) (u v : Ω → Twins F)
      (x : Ω → V F (n+1)) (l h : Ω → F)
      (c : Draw Ω F) (oe : Fixed c e) (os : Fixed c s) (ou : Fixed c u)
      (wire : Wire (fun w => operand (values (e w) a) (c.get w)) s
        (fun w => proj (c.get w) (u w false)) (fun w => proj (c.get w) (u w true)) x l h)
      (checked : ∀ w, P w → l w=h w*proj (c.get w) (merge (v w)))
      (tail : Walk k (n+1) a x v) : Walk (k+1) n (grow a) s u

variable [Fintype Ω] [Fintype F] [DecidableEq F] {P e}

/--
id: F5995
from: [I0786, F5974, F5982, F5983, F5986, F5993]
keywords: [fraction walk, scalar last layer, inherited pairs, arbitrary depth, common source]

All scalar and paired layers of this walk use the same source.
The bottom check addresses the shifted leaves at their actual
point. No bound on the number of distinct labels is needed here.
-/
theorem Walk.cost {a : Forest I (n+1)} {s : Ω → V F n} {u : Ω → Twins F}
    (r : Walk P e k n a s u) :
    Cost (Q F) (fee k n) P (fun w => u w=children (values (e w) a) (s w)) := by
  induction r with
  | endLayer p s u k v x l h t c oe os ou ok sealed ot ox ov wire checked finish =>
    have f := Q4Siblings.line c (fun w => shifted (e w ∘ p) (t.get w)) x v
      (fun w z => by dsimp only; rw [sealed,ot]) ox ov
    have g := finalLayer t (fun w => e w ∘ p) s u k v x l h
      (fun w z => by dsimp only; rw [oe]) os ou ok wire
    exact Q4Path.append (f.map (fun w a b => ⟨finish w a,b⟩)) g
      fun w a b => ⟨checked w a,b⟩
  | up a s u v x l h c oe os ou wire checked tail ih =>
    have g := layer c (fun w => values (e w) a) s u v x l h
      (fun w z => by dsimp only; rw [oe]) os ou wire
    exact Q4Path.append ih g fun w a b => ⟨checked w a,b⟩

/--
id: F5996
from: [I0786, F5981, F5986, F5994, F5995]
keywords: [fraction descent, root equality, common multiset, one scalar line, occurrence sum]

The claimed fraction, including the denominator before inversion,
is certified by the walk and the root check.
-/
theorem whole {a : Forest I 1} {s : Ω → V F 0} {u : Ω → Twins F}
    (r : Walk P e k 0 a s u)
    (c : Draw Ω F) (claim : Ω → F × F) (oe : Fixed c e) (oc : Fixed c claim)
    (checked : ∀ w, P w → proj (c.get w) (claim w)=proj (c.get w) (merge (u w))) :
    Cost (Q F) (fee k 0+1) P (fun w => claim w=PairedTrees.reduce (e w) (Q4Path.root a)) := by
  refine Q4Path.append r.cost (Q4Fraction.root c claim
    (fun w => PairedTrees.reduce (e w) (Q4Path.root a)) u oc
    (fun w z => by dsimp only; rw [oe])) ?_
  intro w h b
  exact ⟨checked w h,by rw [b,node]⟩

/--
id: F5997
from: [I0786, F5909, F5996]
keywords: [three depths, five slabs, price, scalar leaf]

Compare the constructor cost to the sums over the public depths.
-/
theorem prices : fee 26 0+1=Q4Trees.fee 28 ∧ fee 25 0+1=Q4Trees.fee 27 ∧
    fee 23 0+1=Q4Trees.fee 25 := by decide

end
end Akita.Q4Branches
