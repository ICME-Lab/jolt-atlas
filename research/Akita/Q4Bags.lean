import Akita.Q4Branches
import Akita.Q4Lookup

/-! I0786. Reader-facing equations for the four range trees and the
five rational trees, including the zero-weight padding. -/
namespace Akita.Q4Bags
open Q4Field Q4Words Q4Rational Q4Lookup Finset RowCheck
open Q4Siblings (Sides Scalar)
open Q4Path (Forest)
open Q4Carry (theta)
open scoped Q4Field
noncomputable section

abbrev Bin := Bool × Col × Addr
abbrev Slab := Fin 5
abbrev Tensor := Bool → Scalar E 6
abbrev WordPair := Bool → Sides E

structure Layout where
  word : Bool → Forest Site 1
  count : Bool → Forest Bin 6
  index : Bool → Col → Row 6
  frac : Slab → Forest Place 1
  words : leaves (Q4Path.root (word false))+leaves (Q4Path.root (word true))=allWords.val
  bins : ∀ b j, leaves (count false (index b j))+leaves (count true (index b j))=
    allCells.val.map (fun i => (b,j,i))

def factor (z : Source) (r : E × E) (i : Site) := r.1-code (wide i) (z.word i)
def gate (z : Source) (r : E × E) (i : Bin) :=
  if i.1 then r.2-bits z i.2.1 i.2.2
  else 1+(r.1-cell i.2.2-1)*bits z i.2.1 i.2.2
def both (p : Sides E) := p false * p true
def bin (d : Layout) (u : Tensor) (b : Bool) (j : Col) :=
  u false (d.index b j)*u true (d.index b j)

def checked (d : Layout) (z : Source) (r : E × E) (p : WordPair) (u : Tensor) :=
  (∀ j, bin d u true j=r.2^(1114112-z.ones j)*(r.2-1)^z.ones j) ∧
  both (p false)*both (p true)=(∏ j ∈ planes, (bin d u false j)^power j)

def wordOK (d : Layout) (z : Source) (r : E × E) (p : WordPair) (b : Bool) :=
  both (p b)=((leaves (Q4Path.root (d.word b))).map (factor z r)).prod
def countOK (d : Layout) (z : Source) (r : E × E) (u : Tensor) (b : Bool) :=
  u b=Q4Path.reduce (gate z r) (d.count b)

/--
id: F5998
from: [I0786, F5989, F5992, F5923]
keywords: [two count trees, polynomial factors, common gate, tagged address, full enumeration]

For either type of column both alphabet subtrees together give
the claimed product over the full address set, even for nonbits.
-/
theorem column (d : Layout) (z : Source) (r : E × E) (u : Tensor)
    (h : ∀ b, countOK d z r u b) (b : Bool) (j : Col) :
    bin d u b j=∏ i ∈ allCells, gate z r (b,j,i) := by
  have a := h false
  have f := h true
  unfold countOK at a f
  rw [bin,a,f,Q4Path.reduce,Q4Path.reduce,← Multiset.prod_add,
    ← Multiset.map_add,d.bins,Multiset.map_map]
  rfl

/--
id: F5999
from: [I0786, F5998, F5920, F5923]
keywords: [monic range, product roots, counter powers, complete comparison]

Genuine root claims give both comparisons at the actual pole pair.
No claim about the leaf ranges is used to establish this implication.
-/
theorem early (d : Layout) (z : Source) (r : E × E) (p : WordPair) (u : Tensor)
    (ok : checked d z r p u) (w : ∀ b, wordOK d z r p b) (c : ∀ b, countOK d z r u b) :
    passes z r := by
  constructor
  · intro j _
    have h := ok.1 j
    rw [column d z r u c] at h
    rw [TaggedProducts.product,Multiset.map_map,Q4Words.layout.2.2.1]
    exact h
  have a := w false
  have b := w true
  have h := ok.2
  unfold wordOK at a b
  rw [a,b,← Multiset.prod_add,← Multiset.map_add,d.words] at h
  rw [TaggedProducts.product,bag,Multiset.map_map]
  refine h.trans (prod_congr rfl fun j _ => ?_)
  rw [column d z r u c]
  rfl

variable {Ω : Type*}
def cover (d : Layout) (a : Transcript Ω) (w : Ω) :=
  (∑ j, leaves (Q4Path.root (d.frac j)))=coverage (a.v w)
def coeff (a : Transcript Ω) (w : Ω) := Q4Column.spread a.e (a.h w) (a.x w)
def terms (a : Transcript Ω) (w : Ω) :=
  entry (a.v w) (a.z.get w) (a.p.get w) (theta (a.x w)) (coeff a w)
abbrev Fractions := Slab → E × E
def fracOK (d : Layout) (a : Transcript Ω) (w : Ω) (q : Fractions) (j : Slab) :=
  q j=PairedTrees.reduce (terms a w) (Q4Path.root (d.frac j))
def terminal (a : Transcript Ω) (w : Ω) (q : Fractions) :=
  (∀ j, (q j).2≠0) ∧
  Q4Histogram.labels (a.v w).b (coeff a w) (a.z.get w)-a.t w=
    a.y.get w * HistogramColumn.unit (theta (a.x w)) * ∑ j, Q4Rational.div (q j)

/--
id: F6000
from: [I0786, F5996, F5964, F5968]
keywords: [rational trees, mixed column, inverse, late pole, shared histogram]

After the root tests use exactly the claimed denominators. The
terminal scalar includes the same histogram projection in both
the label term and the weights of the dictionary occurrences.
-/
theorem late (d : Layout) (a : Transcript Ω) (w : Ω) (q : Fractions)
    (s : cover d a w) (t : terminal a w q) (g : a.g w=(a.v w).m.eval (a.z.get w))
    (h : ∀ j, fracOK d a w q j) : passed a w := by
  have eq : q=fun j => PairedTrees.reduce (terms a w) (Q4Path.root (d.frac j)) := funext h
  rw [eq] at t
  exact ⟨⟨fun j => Q4Path.root (d.frac j),s,t⟩,g⟩

end
end Akita.Q4Bags
