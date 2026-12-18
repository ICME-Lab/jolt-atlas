import Akita.Q4Fraction
import Akita.Q4Rational

/-! I0786. Link all layers of a product tree to the same multiset.
The accepting event also carries the checked wire equations. -/
namespace Akita.Q4Path
open Q4Tape Q4Trees Q4Sweep Q4Siblings Suffix RowCheck EntryPrices Finset
open Q4Rational (leaves)
noncomputable section
variable {F I : Type} [Field F] {Ω : Type*} {k n : ℕ}

abbrev Forest (I : Type) (n : ℕ) := Row n → PairedTrees.Tree I
def grow (a : Forest I (n+1)) : Forest I n :=
  fun i => .node (a (Fin.cons false i)) (a (Fin.cons true i))
def single (p : Row n → I) : Forest I n := fun i => .leaf (p i)
def root (a : Forest I 1) : PairedTrees.Tree I := grow a (fun _ => false)
def reduce (e : I → F) (a : Forest I n) : Scalar F n :=
  fun i => ((leaves (a i)).map e).prod

/--
id: F5984
from: [I0786, F5938, F5973]
keywords: [product tree, ordered children, low coordinate, parent product, multiset]

The next sibling pair multiplies exactly the two adjacent subtrees.
-/
theorem fold (e : I → F) (a : Forest I (n+1)) :
    parent (reduce e a)=reduce e (grow a) := by
  funext i
  simp only [parent,CommonSquares.plane,reduce,grow,leaves,Multiset.map_add,Multiset.prod_add]

/--
id: F5985
from: [I0786, F5948]
keywords: [zero dimensional projection, root sibling, product]

At depth zero the sibling claim is the actual entry.
-/
theorem empty (a : Scalar F 1) (s : V F 0) (i : Bool) :
    read a s i=a (Fin.cons i (fun _ => false)) := by
  rw [Q4Siblings.read,Subsingleton.elim s (Q4Cube.corner (fun _ => false)),Q4Cube.vertex]
  rfl

/--
id: F5986
from: [I0786, F5894, F5895]
keywords: [chain rule, accepted transcript, persistent assumptions, adaptive check]

Retain the acceptance equations when chaining local implications.
The focus is the joint event on the full tape.
-/
theorem append [Fintype Ω] {q d l : ℕ} {P R S T : Ω → Prop}
    (a : Cost q d P R) (b : Cost q l S T) (step : ∀ w, P w → R w → S w) :
    Cost q (d+l) P T := by
  apply Cost.chain _ b
  exact a.map fun w h bad => ⟨h,fun t => bad (step w h t)⟩

/--
id: F5987
from: [I0786, F5906]
keywords: [weighted depth, top layer, product walk, price recursion]

Expose the top layer while preserving the single terminal charge.
-/
theorem priceStep (n k : ℕ) : price (n+1) (k+1)=price (n+2) k+(n+1)*2 := by
  rw [price,price,sum_range_succ']
  simp only [← Nat.add_assoc,Nat.add_zero,show ∀ i, n+1+i+1=n+2+i by intro; omega]

variable (P : Ω → Prop) (e : Ω → I → F)
inductive Path : (k n : ℕ) → Forest I (n+1) → (Ω → V F n) → (Ω → Sides F) → Prop
  | bottom {n : ℕ} (p : Row (n+1) → I) (s : Ω → V F n) (u : Ω → Sides F)
      (c : Draw Ω F) (oe : Fixed c e) (os : Fixed c s) (ou : Fixed c u)
      (finish : ∀ w, P w → Mixed (c.get w) (u w)=project (e w ∘ p) (Fin.cons (c.get w) (s w))) :
      Path 0 n (single p) s u
  | up {n k : ℕ} (a : Forest I (n+2)) (s : Ω → V F n) (u v : Ω → Sides F)
      (x : Ω → V F (n+1)) (l h : Ω → F)
      (wire : Wire (fun w => operand (reduce (e w) a)) s
        (fun w => u w false) (fun w => u w true) x l h)
      (checked : ∀ w, P w → l w=h w*(v w false*v w true))
      (tail : Path k (n+1) a x v) : Path (k+1) n (grow a) s u

variable [Fintype Ω] [Fintype F] [DecidableEq F] {P e}

/--
id: F5988
from: [I0786, F5974, F5975, F5984, F5986, F5987]
keywords: [arbitrary depth, product tree, true siblings, scalar line, adaptive messages]

The bottom line is checked only once. The low vertex pairing is
the same pairing used by the product at every level.
-/
theorem Path.cost {a : Forest I (n+1)} {s : Ω → V F n} {u : Ω → Sides F}
    (r : Path P e k n a s u) : Cost (Q F) (price (n+1) k) P
      (fun w => u w=read (reduce (e w) a) (s w)) := by
  induction r with
  | bottom p s u c oe os ou finish =>
    have eq (w : Ω) : reduce (e w) (single p)=e w ∘ p := by
      ext i
      simp [reduce,single,leaves]
    simp only [price,range_zero,sum_empty,add_zero,eq]
    exact (Q4Siblings.line c (fun w => e w ∘ p) s u
      (fun w z => by dsimp only; rw [oe]) os ou).map
        fun w a b => ⟨finish w a,b⟩
  | up a s u v x l h wire checked tail ih =>
    rw [priceStep]
    have f := Q4Siblings.layer (fun w => reduce (e w) a) s u v x l h wire
    simp only [fold] at f
    exact append ih f fun w ok q => ⟨checked w ok,q⟩

/--
id: F5989
from: [I0786, F5985, F5988, F5894]
keywords: [word tree, two roots, product, multiset, power]

Both halves together give exactly the product of the specified
leaf values on this tree. Multiplicities are preserved.
-/
theorem words {a : Forest I 1} {s : Ω → V F 0} {u : Ω → Sides F}
    (r : Path P e k 0 a s u) : Cost (Q F) (price 1 k) P
      (fun w => u w false*u w true=((leaves (root a)).map (e w)).prod) := by
  apply r.cost.map
  intro w h bad
  refine ⟨h,fun g => bad ?_⟩
  rw [g,empty,empty,root,grow,leaves,Multiset.map_add,Multiset.prod_add]
  rfl

end
end Akita.Q4Path
