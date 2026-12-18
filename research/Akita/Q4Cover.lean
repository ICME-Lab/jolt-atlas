import Akita.Q4Packing

/-! I0788. Multiset coverage of the reflected occurrence placement
and the two distinct gaps in the last slab. -/
namespace Akita.Q4Cover
open Q4Histogram Q4Rational Q4Labels Q4Bags Finset
noncomputable section

abbrev Flat := Fin 973078528
abbrev Pieces := Occ ⊕ (Fin 196608 ⊕ (Line ⊕ Fin 1310720))
abbrev Blocks := Fin (2^28) ⊕ (Fin (2^28) ⊕ (Fin (2^28) ⊕ (Fin (2^27) ⊕ Fin (2^25))))
def plus {A B : Type} {m n : ℕ} (a : A ≃ Fin m) (b : B ≃ Fin n) : A ⊕ B ≃ Fin (m+n) :=
  (Equiv.sumCongr a b).trans finSumFinEquiv

def parts : Pieces ≃ Flat :=
  plus (Equiv.refl _) (plus (Equiv.refl _) (plus (Equiv.refl _) (Equiv.refl _)))
def slab : Blocks ≃ Flat :=
  plus (Equiv.refl _) (plus (Equiv.refl _) (plus (Equiv.refl _)
    (plus (Equiv.refl _) (Equiv.refl _))))
def cell : Pieces → Place
  | .inl i => .site i
  | .inr (.inl _) => .dummy
  | .inr (.inr (.inl i)) => .slot i
  | .inr (.inr (.inr _)) => .dummy

def lookup (b : Blocks) := cell (parts.symm (slab b))

/--
id: F6009
from: [I0788, F4483, E05566]
keywords: [dictionary segment, padding, absolute offset, slab four, occupied sites]

The first hole starts after the 1152 diagonals of length 512.
The dictionary address is relative to the 91st block in the last
slab, counting from zero.
-/
theorem offset (i : Occ) (j : Line) (a : Fin 196608) (b : Fin 1310720) :
    (parts (.inl i)).val=i.val ∧
    (parts (.inr (.inl a))).val=3672*2^18+1152*512+a.val ∧
    (parts (.inr (.inr (.inl j)))).val=3*2^28+2^27+91*2^18+j.val ∧
    (parts (.inr (.inr (.inr b)))).val=3*2^28+2^27+123*2^18+b.val := by
  change i.val=i.val ∧ 963182592+a.val=_ ∧ 963182592+(196608+j.val)=_ ∧
    963182592+(196608+(8388608+b.val))=_
  omega

/--
id: F6010
from: [I0788, F5939]
keywords: [multiset, regrouping, singleton sum, multiplicity]

Express the leaf bag as the sum of singletons, without a
decidability assumption on the label type.
-/
theorem bag {I J : Type} (s : Finset I) (g : I → J) :
    (∑ i ∈ s, ({g i} : Multiset J))=s.val.map g := by
  have q := Multiset.sum_map_singleton (s.val.map g)
  rw [Multiset.map_map] at q
  exact q

/--
id: F6011
from: [I0788, F6007, F6009, F6010, F5940]
keywords: [five slabs, coverage, all times, exact multiplicity, zero weights]

For the full 1024-row reader all 963182592 time and feature
occurrences enter the kernel, as do every dictionary entry and
both gaps. No assumption that the pole avoids zero is needed.
-/
theorem cover (v : Input) (full : v.s=univ) :
    (∑ b : Blocks, ({lookup b} : Multiset Place))=coverage v := by
  have labels : rows=univ := Classical.choose_spec
    (show ∃ s : Finset Line, s=univ from ⟨univ,rfl⟩)
  let e := slab.trans parts.symm
  have eq := Equiv.sum_comp e (fun i => ({cell i} : Multiset Place))
  refine eq.trans ?_
  rw [Fintype.sum_sum_type,Fintype.sum_sum_type,Fintype.sum_sum_type]
  simp only [cell,sum_const,card_univ,Fintype.card_fin,Multiset.nsmul_singleton]
  rw [bag,bag,coverage,full,labels,show 1507328=196608+1310720 from rfl,
    Multiset.replicate_add]
  have rotate (a b c d : Multiset Place) : a+(b+(c+d))=a+c+(b+d) := by
    rw [add_assoc a c,add_left_comm b]
  exact rotate _ _ _ _

def group : Slab → Multiset Place :=
  Fin.cons (∑ x : Fin (2^28), ({lookup (.inl x)} : Multiset Place))
  (Fin.cons (∑ x : Fin (2^28), ({lookup (.inr (.inl x))} : Multiset Place))
  (Fin.cons (∑ x : Fin (2^28), ({lookup (.inr (.inr (.inl x)))} : Multiset Place))
  (Fin.cons (∑ x : Fin (2^27), ({lookup (.inr (.inr (.inr (.inl x))))} : Multiset Place))
  (fun _ : Fin 1 => ∑ x : Fin (2^25), ({lookup (.inr (.inr (.inr (.inr x))))} : Multiset Place)))))

/--
id: F6012
from: [I0788, F6011, F6000]
keywords: [per slab coverage, five roots, placement, join, dummy leaves]

It suffices to check each physical tree against its own list
of addresses. The order inside a subtree can be arbitrary.
-/
theorem five (v : Input) (full : v.s=univ) (t : Slabs)
    (per : ∀ j, leaves (t j)=group j) :
    ∑ j, leaves (t j)=coverage v := by
  have eq : ∑ j, leaves (t j)=∑ j, group j := sum_congr rfl fun j _ => per j
  rw [eq,Fin.sum_univ_succ,Fin.sum_univ_succ,Fin.sum_univ_succ,
    Fin.sum_univ_succ,Fin.sum_univ_one,← cover v full]
  rw [Fintype.sum_sum_type,Fintype.sum_sum_type,Fintype.sum_sum_type,Fintype.sum_sum_type]
  simp only [group,Fin.cons_zero,Fin.cons_succ]

end
end Akita.Q4Cover
