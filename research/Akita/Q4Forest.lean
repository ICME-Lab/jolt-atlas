import Akita.Q4Inventory

/-! I0797. The last five roots and the full union. -/
namespace Akita.Q4Forest
open Q4Field Q4Inventory Q4Interval Q4Cover Q4Bags Q4Rational Q4Late Finset
open scoped Q4Field
noncomputable section

def slice : Slab → ℕ → Place :=
  Fin.cons (fun i => Q4Cover.lookup (.inl (Q4Raw.idx i)))
  (Fin.cons (fun i => Q4Cover.lookup (.inr (.inl (Q4Raw.idx i))))
  (Fin.cons (fun i => Q4Cover.lookup (.inr (.inr (.inl (Q4Raw.idx i)))))
  (Fin.cons (fun i => Q4Cover.lookup (.inr (.inr (.inr (.inl (Q4Raw.idx i))))))
  (fun _ : Fin 1 => fun i => Q4Cover.lookup (.inr (.inr (.inr (.inr (Q4Raw.idx i)))))))))

def trees (j : Slab) := forest 1 (depth j+1) (slice j)

/--
id: F6277
from: [I0797, F6009, F6012, F6271]
keywords: [five fraction roots, complete binary subtrees, two bottom layers]

The height of each tree is the number of interior descents
plus two. The last descent includes the scalar leaf reduction.
-/
theorem slab (j : Slab) : leaves (Q4Path.root (trees j))=group j := by
  have h {n : ℕ} [NeZero n] (i : Fin n) : Q4Raw.idx i.val=i :=
    Fin.ext (Nat.mod_eq_of_lt i.isLt)
  rw [trees,Q4Interval.all]
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun j => ?_)))) j
  all_goals
    simp only [slice,group,Fin.cons_zero,Fin.cons_succ]
    apply sum_congr rfl
    intro i _
    erw [h i]

/--
id: F6278
from: [I0797, F6012, F6277]
keywords: [five slabs, exact multiset, occurrence positions, slot positions, dummy holes]

The complete numerical forests have precisely the required
963182592 occurrence, 8388608 slot and 1507328 dummy leaves.
-/
theorem complete (v : Q4Histogram.Input) (h : v.s=univ) :
    (∑ j, leaves (Q4Path.root (trees j)))=coverage v :=
  five v h (fun j => Q4Path.root (trees j)) slab

def layout : Layout :=
  ⟨Q4Inventory.words,bins,rootIndex,trees,Q4Inventory.complete,columns⟩

variable {k : ℕ} {Ω : Type*} (s : Q4Body.Lane k Ω)
def ordered :=
  s.r.b.d=layout ∧
  (∀ b, (s.range.u b).index=address b ∘ nat) ∧
  (∀ b, (s.range.c b).index=label b ∘ nat) ∧
  (∀ j, (s.col.f j).index=slice j ∘ nat)

/--
id: F6279
from: [I0797, F6273, F6276, F6278, F6196]
keywords: [actual trees, denominator guard, occurrence coverage, authenticated layout]

With the displayed concrete layout the only additional guard at
the fraction roots is the actual nonzero denominator check.
-/
theorem guards (w : Ω) (l : Q4Body.Layout s w) (o : s.r.b.d=layout) :
    Q4Late.guards s.r.b w ↔ ∀ j, (s.r.b.q w j).2≠0 := by
  refine ⟨fun h => h.2,fun h => ⟨?_,h⟩⟩
  rw [Q4Bags.cover,o]
  exact complete _ l.auth.2.1.2.1

end
end Akita.Q4Forest
