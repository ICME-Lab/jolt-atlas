import Akita.Q4Checksums

/-! I0798. Price an adaptive implication with a fixed early table.
No word assertion is needed while pricing a bad auxiliary column. -/
namespace Akita.Q4OneDraw
open Q4Words Q4Field Q4Overflow Q4Recode Q4Checksums Q4Tape Q4Bucket
  TaggedProducts BitColumns Suffix Finset
open scoped Q4Field
noncomputable section
variable (s : Source)
def low (x : E) :=
  ∏ j ∈ below, (∏ i ∈ allCells, (1+(x-cell i-1)*bits s j i))^power j
def high (x : E) := ∏ i ∈ live s, (x-key (Q4Reserve.row s i))
def compare (x : E) := product (bag s) x=low s x*high s x^chunk
def receipt (x : E × E) := pass s x.2 ∧ (good s → compare s x.1)
def exactCounts := good s ∧ bag s=items s

/--
id: F6313
from: [I0798, F5547, F6282, F6283, F6304]
keywords: [degree, high factors, count totals, sparse list, active columns]

Even for an arbitrary high list the two word polynomials have
equal degree once the low counts are correct.
-/
theorem lengths (g : lower s) :
    (bag s).card=2^31 ∧ (items s).card=2^31 := by
  refine ⟨(Multiset.card_map ..).trans Q4Words.layout.2.2.2,?_⟩
  have t := (BitColumns.join below allCells cell (bits s) power s.ones g 0).1
  rw [items,Multiset.card_add,t,list,Multiset.card_nsmul,Multiset.card_map,
    ← card_def,(fits s).2]
  exact mass s

/--
id: F6314
from: [I0798, F5547, F6313]
keywords: [monic, actual word comparison, 25 columns, sparse exponent]

The high product is raised only after multiplying the individual
keys. Repetition does not require the high entries to be distinct.
-/
theorem evaluate (g : lower s) (x : E) :
    compare s x ↔ product (bag s) x=product (items s) x := by
  have t := (BitColumns.join below allCells cell (bits s) power s.ones g x).2
  have u (m : ℕ) (v w : Multiset E) :
      product (v+m • w) x=product v x*product w x^m := by
    simp only [product,Multiset.map_add,Multiset.map_nsmul,Multiset.prod_add,Multiset.prod_nsmul]
  rw [compare,items,u,t]
  have h : high s x=product (list s) x := by
    rw [product,list,Multiset.map_map]
    rfl
  rw [h]
  rfl

/--
id: F6315
from: [I0798, F6311, F6314]
keywords: [honest products, all challenges, no excluded roots]

Both comparisons hold on the entire field for any exact solution.
-/
theorem honest (e : exactCounts s) (x : E × E) : receipt s x :=
  ⟨Q4Checksums.honest s e.1 x.2,fun g => (evaluate s g.1 x.1).mpr (by rw [e.2])⟩

/--
id: F6316
from: [I0798, F5548, F6312, F6313, F6314]
keywords: [single guard, adaptive order, early labels, one 31-bit degree]

Only require a word comparison on the branch where all count
tests have their correct underlying meaning. Both branches fit the
original 2^31 bound. An event can depend on all later responses.
-/
theorem risk (bad : ¬exactCounts s) (u : Finset (E × E))
    (h : ∀ x ∈ u, receipt s x) : Suffix.bound (Q E) (2^31) u := by
  suffices t : u.card≤2^31*Fintype.card E by
    unfold Suffix.bound Q
    rw [Fintype.card_prod,← mul_assoc]
    exact Nat.mul_le_mul_right _ t
  by_cases g : good s
  · have no : bag s≠items s := fun b => bad ⟨g,b⟩
    obtain ⟨v,t,q⟩ := BitColumns.one no
    rw [(lengths s g.1).1,(lengths s g.1).2,max_self] at t
    have sub : u ⊆ v ×ˢ univ := fun x hx =>
      mem_product.mpr ⟨q _ ((evaluate s g.1 x.1).mp ((h x hx).2 g)),mem_univ _⟩
    refine (card_le_card sub).trans ?_
    rw [card_product,card_univ]
    exact Nat.mul_le_mul_right _ t
  obtain ⟨v,t,q⟩ := Q4Checksums.bad s g
  have sub : u ⊆ univ ×ˢ v := fun x hx =>
    mem_product.mpr ⟨mem_univ _,q _ (h x hx).1⟩
  refine (card_le_card sub).trans ?_
  rw [card_product,card_univ,mul_comm]
  exact Nat.mul_le_mul_right _ (t.trans (by decide))

variable {Ω : Type*} [Fintype Ω] {P : Ω → Prop}

/--
id: F6317
from: [I0798, F5891, F6316]
keywords: [unconditioned tape, recoded histogram, first pole, genuine product]

The candidate including its auxiliary data is fixed before
the guarded pair. The new order still costs one word degree.
-/
theorem cost (z : Ω → Source) (x : Draw Ω (E × E)) (f : Fixed x z)
    (h : ∀ w, P w → receipt (z w) (x.get w)) :
    Cost (Q E) (2^31) P (fun w => exactCounts (z w)) := by
  apply exchange x
  intro w u hit
  by_cases ok : exactCounts (z w)
  · have empty : u=∅ := eq_empty_of_forall_notMem fun a ha =>
      (hit a ha).2 (by rw [f]; exact ok)
    simp [empty,Suffix.bound]
  apply risk (z w) ok
  intro a ha
  have t := h _ (hit a ha).1
  rwa [f,x.read] at t

end
end Akita.Q4OneDraw
