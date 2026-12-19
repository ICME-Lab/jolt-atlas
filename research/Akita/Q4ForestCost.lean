import Akita.Q4Order

/-! I0819. The concrete nine ordered families. -/
namespace Akita.Q4ForestCost
open Q4Program Q4Question Q4Field Q4Words Q4Bags Q4Late Q4Rational
  Q4Inventory Q4Interval Q4Order Suffix
open scoped Q4Field
noncomputable section
variable {W : Type} {b : Book} {w : W}

def wordSteps (_ : Bool) := Q4ProductFlow.script 0 29
def countSteps (i : Bool) := draw (V E 5) 5 :: Q4ProductFlow.script 5 (Q4Ranges.width i)
def fracSteps (i : Slab) := draw E 1 :: post (Q4Fraction.Twins E) ::
  Q4FractionFlow.script 0 (depth i)
abbrev front := wordSteps false ++ wordSteps true
abbrev back := countSteps false ++ countSteps true
abbrev late := list 5 fracSteps

abbrev Words := Bool → Q4ProductFlow.End 30
abbrev Counts := (i : Bool) → Q4ProductFlow.End (Q4ProductFlow.width 5 (Q4Ranges.width i))
abbrev Fracs := (i : Slab) → Q4FractionFlow.End (Q4FractionFlow.width 0 (depth i))

def word (e : W → Site → E) (z : WordPair) : Flow W Words front :=
  both (X:=fun _ => Q4ProductFlow.End 30) (l:=wordSteps)
    (fun i => Q4ProductFlow.run e (address i) 0 29 0 (z i))
def count (e : W → Bin → E) (z : Tensor) : Flow W Counts back :=
  both (X:=fun i => Q4ProductFlow.End (Q4ProductFlow.width 5 (Q4Ranges.width i)))
    (l:=countSteps) (fun i => Q4ProductFlow.count e (label i) (Q4Ranges.width i) (z i))
def frac (e : W → Place → E × E) (z : Fractions) : Flow W Fracs late :=
  series 5 (X:=fun i => Q4FractionFlow.End (Q4FractionFlow.width 0 (depth i)))
    (l:=fracSteps) (fun i => Q4FractionFlow.tree e (Q4Forest.slice i) (depth i) (z i))

/--
id: F6894
from: [I0819, F6885, F6888]
keywords: [endpoint width, posted coordinates, arbitrary depth]

The recursive return type exposes exactly the full point width.
-/
theorem dim (n k : ℕ) : Q4ProductFlow.width n k=k+(n+1) := by
  induction k generalizing n with
  | zero => simp [Q4ProductFlow.width]
  | succ k ih =>
    rw [Q4ProductFlow.width,ih]
    omega

def pt {m n : ℕ} (e : m=n) (x : V E m) : V E n := e ▸ x
def cx (x : Counts) (i : Bool) := pt (dim 5 (Q4Ranges.width i)) (x i).x
def fx (x : Fracs) (i : Slab) := pt (dim 1 (depth i)) (x i).x

/--
id: F6895
from: [I0819, F6278, F6885, F6891]
keywords: [word pair, two forests, 30 coordinates, chronological path]

Both word endpoints use the positions of the actual inventory.
-/
theorem words {e : W → Site → E} {z : WordPair} {v : Words}
    (r : Gives b w (word e z) v) (i : Bool) :
    Q4ProductWalk.Path b (e w) 0 (Q4Inventory.words i) 0 (z i)
      (address i ∘ nat) (v i).x (v i).line := by
  unfold word at r
  have h := pair r i
  exact Q4ProductFlow.path h

/--
id: F6896
from: [I0819, F6278, F6886, F6891, F6894]
keywords: [count inventory, chronological path, two endpoint widths]

The two count endpoints use their respective bin coordinates.
-/
theorem counts {e : W → Bin → E} {z : Tensor} {v : Counts}
    (r : Gives b w (count e z) v) (i : Bool) :
    Q4ProductWalk.Count b (e w) (bins i) (z i)
      (label i ∘ nat) (cx v i) (v i).line := by
  unfold count at r
  have h := Q4ProductFlow.split (pair r i)
  have castPoint {m n : ℕ} (t : m=n) (x : V E m)
      (a : Q4ProductWalk.Count b (e w) (bins i) (z i) (label i ∘ nat) x (v i).line) :
      Q4ProductWalk.Count b (e w) (bins i) (z i) (label i ∘ nat) (pt t x) (v i).line := by
    subst n
    exact a
  exact castPoint _ _ h

/--
id: F6897
from: [I0819, F6278, F6889, F6892, F6894]
keywords: [five fractions, ordered slabs, projected endpoints]

The slab order and all five shifts come from one chronological replay.
-/
theorem fractions {e : W → Place → E × E} {z : Fractions} {v : Fracs}
    (r : Gives b w (frac e z) v) (i : Slab) :
    Q4RationalWalk.Tree b (e w) (Q4Forest.trees i) (z i)
      (Q4Forest.slice i ∘ nat) (fx v i) (v i).line (v i).shift := by
  unfold frac at r
  have h := Q4FractionFlow.full (each r i)
  have castPoint {m n : ℕ} (t : m=n) (x : V E m)
      (a : Q4RationalWalk.Tree b (e w) (Q4Forest.trees i) (z i) (Q4Forest.slice i ∘ nat)
        x (v i).line (v i).shift) :
      Q4RationalWalk.Tree b (e w) (Q4Forest.trees i) (z i) (Q4Forest.slice i ∘ nat)
        (pt t x) (v i).line (v i).shift := by
    subst n
    exact a
  exact castPoint _ _ h

/--
id: F6898
from: [I0819, F6887, F6890, F6893, F6895, F6896, F6897]
keywords: [concrete debit, nine trees, chronological response price, ordered forest]

This bill is obtained from the lists used by the public programs.
It includes both splits and all five first projections.
-/
theorem debit : bill front=1742 ∧ bill back=1064 ∧ bill late=3716 ∧
    bill (front++back++late)=6522 := by
  have a : bill front=1742 := by
    rw [front,Q4Program.add,wordSteps,wordSteps,Q4ProductFlow.debit]
  have c : bill back=1064 := by
    simp only [back,Q4Program.add,countSteps,bill,Q4ProductFlow.debit]
    decide
  have f : bill late=3716 := by
    rw [late,Q4Order.debit]
    simp only [fracSteps,bill,Q4FractionFlow.debit,Fin.sum_univ_succ,Finset.univ_eq_empty,
      Finset.sum_empty]
    decide
  exact ⟨a,c,f,by rw [Q4Program.add,Q4Program.add,a,c,f]⟩

end
end Akita.Q4ForestCost
