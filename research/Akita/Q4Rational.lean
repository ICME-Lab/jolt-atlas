import Akita.Q4Histogram
import Akita.PairedTrees

/-! I0785. From genuine rational roots to the single pole equality.
An inactive cell still has a denominator in the wire computation. -/
namespace Akita.Q4Rational
open PairedTrees Finset Q4Field Q4Labels Q4Histogram
open scoped Q4Field
noncomputable section

variable {F I J : Type} [Field F]
def leaves : PairedTrees.Tree I → Multiset I
  | .leaf i => {i}
  | .node a b => leaves a+leaves b
def div (x : F × F) := x.1/x.2

/--
id: F5938
from: [I0785, F0661, F0754, F1156]
keywords: [denominator, fraction root, nonzero leaf, multiset, rational sum]

A genuine nonzero denominator at the root forces nonzero
denominators at all leaves, including those with zero weight.
-/
theorem tree (e : I → F × F) (t : PairedTrees.Tree I) (nz : (reduce e t).2≠0) :
    (∀ i ∈ leaves t, (e i).2≠0) ∧
    div (reduce e t)=((leaves t).map (div ∘ e)).sum := by
  induction t with
  | leaf i => simpa [reduce,leaves] using nz
  | node l r a b =>
    obtain ⟨s,t⟩ := ne_zero_and_ne_zero_of_mul
      (show (reduce e l).2 * (reduce e r).2≠0 from nz)
    obtain ⟨u,w⟩ := a s
    obtain ⟨v,y⟩ := b t
    constructor
    · intro i h
      exact (Multiset.mem_add.mp h).elim (u i) (v i)
    · rw [leaves,Multiset.map_add,Multiset.sum_add,← w,← y]
      exact (Poles.tree _ _ _ _ s t).1

/--
id: F5939
from: [I0785, F5938]
keywords: [rational forest, genuine root, permutation, padding, total]

Only the multiset of locations in the forest matters to the
rational sum. Each separate root must pass its own inverse check.
-/
theorem whole (e : I → F × F) (s : Finset J) (t : J → PairedTrees.Tree I)
    (nz : ∀ j ∈ s, (reduce e (t j)).2≠0) :
    (∀ i ∈ ∑ j ∈ s, leaves (t j), (e i).2≠0) ∧
    (∑ j ∈ s, div (reduce e (t j)))=((∑ j ∈ s, leaves (t j)).map (div ∘ e)).sum := by
  classical
  constructor
  · intro i h
    obtain ⟨j,hj,b⟩ := Multiset.mem_sum.mp h
    exact (tree e (t j) (nz _ hj)).1 i b
  induction s using Finset.induction_on with
  | empty => simp
  | @insert j s h ih =>
    rw [sum_insert h,sum_insert h,Multiset.map_add,Multiset.sum_add,
      (tree e (t j) (nz _ (mem_insert_self _ _))).2,ih (fun k hk => nz _ (mem_insert_of_mem hk))]

inductive Place where
  | site (i : Occ)
  | slot (j : Line)
  | dummy

def coverage (v : Input) :=
  v.s.val.map Place.site + rows.val.map Place.slot + Multiset.replicate 1507328 Place.dummy

def numerator (v : Input) (z p : E) := ∑ i ∈ v.s, ColumnLookup.weights v.w z i / (p-v.u i)

def entry (v : Input) (z p θ : E) (a : Lines) : Place → E × E
  | .site i => (HistogramColumn.live θ * ColumnLookup.weights v.w z i, p-v.u i)
  | .slot j => (-a j/HistogramColumn.unit θ, p-keys v.b j)
  | .dummy => (0,p)

abbrev Slabs := Fin 5 → PairedTrees.Tree Place
def kernel (v : Input) (z p θ : E) (a : Lines) (t : Slabs) :=
  ∑ j, div (reduce (entry v z p θ a) (t j))

/--
id: F5940
from: [I0785, E05546, F5932, F5939]
keywords: [five occurrence slabs, denominator exclusion, padding, inverted roots]

At a successful inversion the pole misses the active support,
every slot in the dictionary and the zero key of the dummy cells.
-/
theorem off (v : Input) (z p θ : E) (a : Lines) (t : Slabs)
    (layout : ∑ j, leaves (t j)=coverage v)
    (nz : ∀ j, (reduce (entry v z p θ a) (t j)).2≠0) :
    p≠0 ∧ p ∉ LateResidues.poles v.s v.u (domain v.b) := by
  have h := (whole (entry v z p θ a) univ t (fun j _ => nz j)).1
  rw [layout,coverage] at h
  constructor
  · exact h .dummy (Multiset.mem_add.mpr (.inr (Multiset.mem_replicate.mpr ⟨by decide,rfl⟩)))
  intro hit
  rcases mem_union.mp hit with s|s
  · obtain ⟨i,hi,rfl⟩ := mem_image.mp s
    exact h (.site i) (Multiset.mem_add.mpr (.inl (Multiset.mem_add.mpr
      (.inl (Multiset.mem_map_of_mem _ hi))))) (sub_self _)
  obtain ⟨i,hi,rfl⟩ := mem_image.mp s
  exact h (.slot i) (Multiset.mem_add.mpr (.inl (Multiset.mem_add.mpr
    (.inr (Multiset.mem_map_of_mem _ hi))))) (sub_self _)

/--
id: F5941
from: [I0785, F4412, F4413, F5552, F5939, F5940]
keywords: [scaled kernel, late histogram, zero corner, occurrence denominator, padded slots]

After multiplication by the safe unit, the kernel is the omitted
occurrence sum times the corner, less the projected slot sum.
The dummy terms vanish even in the zero-corner branch.
-/
theorem scaled (v : Input) (z p θ : E) (a : Lines) (t : Slabs)
    (layout : ∑ j, leaves (t j)=coverage v)
    (nz : ∀ j, (reduce (entry v z p θ a) (t j)).2≠0) :
    HistogramColumn.unit θ * kernel v z p θ a t =
      θ*numerator v z p - query v.b a p := by
  rw [kernel,(whole (entry v z p θ a) univ t (fun j _ => nz j)).2,layout,coverage]
  simp only [Multiset.map_add,Multiset.sum_add,Multiset.map_map,Multiset.map_replicate,
    Multiset.sum_replicate,Function.comp_apply,entry,div,zero_div,smul_zero,add_zero]
  change HistogramColumn.unit θ * ((∑ i ∈ v.s, (HistogramColumn.live θ *
    ColumnLookup.weights v.w z i)/(p-v.u i)) + ∑ j ∈ rows,
      (-a j/HistogramColumn.unit θ)/(p-keys v.b j))=_
  rw [mul_add,mul_sum,mul_sum,numerator,mul_sum,sub_eq_add_neg,query,← sum_neg_distrib]
  apply congrArg₂ (· + ·)
  · refine sum_congr rfl fun i _ => ?_
    rw [← mul_div_assoc,← mul_assoc,(HistogramColumn.scale θ).2,mul_div_assoc]
  refine sum_congr rfl fun j _ => ?_
  rw [← mul_div_assoc,mul_div_cancel₀ _ (HistogramColumn.scale θ).1,neg_div]

end
end Akita.Q4Rational
