import Akita.TaggedProducts

/-! I0741. The dense product has a virtual second coordinate.
The input keys need not lie in the lookup alphabet a priori. -/
namespace Akita.VirtualMarks
open Finset
noncomputable section

variable {I J B F : Type*} [DecidableEq I] [AddCommMonoid B]

def mark (t : Finset J) (p : J → I) (h : I → B) (i : I) :=
  ∑ j ∈ t with p j = i, h (p j)

def dense (s : Finset I) (g : I → B) (t : Finset J) (p : J → I) (h : I → B) :=
  s.val.map fun i => (g i, mark t p h i)

def sparse (t : Finset J) (p : J → I) (h : I → B) (b : J → B) (d : Multiset B) :=
  (t.val.map fun j => (b j, h (p j))) + d.map (fun x => (x, 0))

def agrees (s : Finset I) (g : I → B) (t : Finset J) (p : J → I) (b : J → B)
    (d : Multiset B) :=
  Set.InjOn p ↑t ∧ (∀ j ∈ t, g (p j) = b j) ∧ ∀ i ∈ s, i ∉ t.image p → g i ∈ d

/--
id: F5538
from: [I0741, E05289]
keywords: [linear terminal, sparse routing, scatter, repeats]

The sparse formula for any linear evaluation of the virtual marks
already holds on malformed lists with repeats.
-/
theorem project [Semiring F] (s : Finset I) (t : Finset J) (p : J → I) (h : I → B)
    (valid : ∀ j ∈ t, p j ∈ s) (e : B →+ F) (q : I → F) :
    ∑ i ∈ s, q i * e (mark t p h i) = ∑ j ∈ t, q (p j) * e (h (p j)) := by
  rw [← sum_fiberwise_of_maps_to valid (fun j => q (p j) * e (h (p j)))]
  refine sum_congr rfl fun i _ => ?_
  rw [mark, map_sum, mul_sum]
  exact sum_congr rfl fun j hj => by rw [(mem_filter.mp hj).2]

/--
id: F5539
from: [I0741, E05289]
keywords: [nonzero tag, multiplicity, duplicate position, exact multiset]

Every nonzero mark on the left uses a listed position. Cancellations
cannot help a duplicated position pass the cardinality test.
-/
theorem distinct (s : Finset I) (g : I → B) (t : Finset J) (p : J → I) (h : I → B)
    (b : J → B) (d : Multiset B) (nz : ∀ j ∈ t, h (p j) ≠ 0)
    (eq : dense s g t p h = sparse t p h b d) : Set.InjOn p ↑t := by
  classical
  let active (x : B × B) := x.2 ≠ 0
  have kept := congrArg (fun a => (Multiset.filter active a).card) eq
  have all : Multiset.filter (fun j => h (p j) ≠ 0) t.val = t.val :=
    Multiset.filter_eq_self.mpr nz
  have none : Multiset.filter (fun _ : B => (0:B) ≠ 0) d = 0 :=
    Multiset.filter_eq_nil.mpr (by simp)
  simp only [dense, sparse, Multiset.filter_add, Multiset.filter_map,
    active, Function.comp_def, all, none, Multiset.map_zero, add_zero, Multiset.card_map] at kept
  have n : #{i ∈ s | mark t p h i ≠ 0} = t.card := kept
  have small : {i ∈ s | mark t p h i ≠ 0} ⊆ t.image p := by
    intro i hi
    by_contra hno
    have missing : (t.filter fun j => p j = i) = ∅ := by
      exact filter_eq_empty_iff.mpr fun j hj e => hno (mem_image.mpr ⟨j,hj,e⟩)
    exact (mem_filter.mp hi).2 (by simp [mark,missing])
  exact card_image_iff.mp (le_antisymm card_image_le (n ▸ card_le_card small))

/--
id: F5540
from: [I0741, F5539, E05290]
keywords: [position binding, tail alphabet, virtual mark, sparse list]

An exact match forces the listed keys and membership in the supplied
tail for every omitted site. No sortedness or sign constraint is needed.
-/
theorem decode (s : Finset I) (g : I → B) (t : Finset J) (p : J → I) (h : I → B)
    (b : J → B) (d : Multiset B) (valid : ∀ j ∈ t, p j ∈ s)
    (nz : ∀ j ∈ t, h (p j) ≠ 0) (unique : Set.InjOn h ↑s)
    (eq : dense s g t p h = sparse t p h b d) : agrees s g t p b d := by
  classical
  have inj := distinct s g t p h b d nz eq
  have mem (i : I) (hi : i ∈ s) : (g i, mark t p h i) ∈ sparse t p h b d := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨i,hi,rfl⟩
  refine ⟨inj, ?_, ?_⟩
  · intro j hj
    have single : mark t p h (p j) = h (p j) := by
      unfold mark
      refine sum_eq_single_of_mem (f := fun k => h (p k)) j
        (mem_filter.mpr ⟨hj,show p j = p j from rfl⟩) ?_
      intro k hk ne
      exact (ne (inj (mem_filter.mp hk).1 hj (mem_filter.mp hk).2)).elim
    have m := mem _ (valid _ hj)
    rw [single,sparse,Multiset.mem_add] at m
    rcases m with m|m
    · obtain ⟨k,hk,e⟩ := Multiset.mem_map.mp m
      have a := unique (valid _ hk) (valid _ hj) (congrArg Prod.snd e)
      have q := inj hk hj a
      subst k
      exact (congrArg Prod.fst e).symm
    · obtain ⟨_,_,e⟩ := Multiset.mem_map.mp m
      exact (nz _ hj (congrArg Prod.snd e).symm).elim
  · intro i hi miss
    have none : (t.filter fun j => p j = i) = ∅ :=
      filter_eq_empty_iff.mpr fun j hj e => miss (mem_image.mpr ⟨j,hj,e⟩)
    have m := mem i hi
    rw [show mark t p h i = 0 by simp [mark,none],sparse,Multiset.mem_add] at m
    rcases m with m|m
    · obtain ⟨k,hk,e⟩ := Multiset.mem_map.mp m
      exact (nz _ hk (congrArg Prod.snd e)).elim
    · obtain ⟨x,hx,e⟩ := Multiset.mem_map.mp m
      exact (show x = g i from congrArg Prod.fst e) ▸ hx

/--
id: F5541
from: [I0741, F5540, F2286]
keywords: [two poles, encoding, bad lists, fixed data, product polynomial]

A bad list has at most the squared maximum size in accepting ordered
pole pairs when each pair of base entries is encoded injectively.
-/
theorem risk [Field F] (s : Finset I) (g : I → B) (t : Finset J) (p : J → I)
    (h : I → B) (b : J → B) (d : Multiset B) (valid : ∀ j ∈ t, p j ∈ s)
    (nz : ∀ j ∈ t, h (p j) ≠ 0) (unique : Set.InjOn h ↑s)
    (bad : ¬ agrees s g t p b d) (pack : B × B → F) (one : Function.Injective pack)
    (ok : Finset (F × F))
    (force : ∀ z ∈ ok, ∀ x ∈ ({z.1,z.2} : Set F),
      TaggedProducts.product ((dense s g t p h).map pack) x =
      TaggedProducts.product ((sparse t p h b d).map pack) x) :
    ok.card ≤ max s.card (t.card + d.card) ^ 2 := by
  have diff : (dense s g t p h).map pack ≠ (sparse t p h b d).map pack :=
    fun e => bad (decode _ _ _ _ _ _ _ valid nz unique (Multiset.map_injective one e))
  have result := TaggedProducts.two diff ok
    (fun z hz => ⟨force z hz z.1 (by simp),force z hz z.2 (by simp)⟩)
  simpa [dense,sparse] using result

/--
id: F5542
from: [I0741, F5540]
keywords: [vanishing labels, weighted sparse list, zero extension, arbitrary coefficients]

All weighted uses of a vanishing tail may be carried by the one
list. The contribution need not be independent of the position.
-/
theorem discharge {R : Type*} [AddCommMonoid R] (s : Finset I) (g : I → B)
    (t : Finset J) (p : J → I) (h : I → B) (b : J → B) (d : Multiset B)
    (valid : ∀ j ∈ t, p j ∈ s) (nz : ∀ j ∈ t, h (p j) ≠ 0) (unique : Set.InjOn h ↑s)
    (eq : dense s g t p h = sparse t p h b d) (use : I → B → R)
    (silent : ∀ i ∈ s, ∀ x ∈ d, use i x = 0) :
    ∑ i ∈ s, use i (g i) = ∑ j ∈ t, use (p j) (b j) := by
  obtain ⟨inj,same,rest⟩ := decode _ _ _ _ _ _ _ valid nz unique eq
  calc
    _ = ∑ i ∈ t.image p, use i (g i) :=
      (sum_subset (image_subset_iff.mpr valid) fun i hi miss => silent i hi _ (rest i hi miss)).symm
    _ = _ := by
      rw [sum_image inj]
      exact sum_congr rfl fun j hj => by rw [same j hj]

end
end Akita.VirtualMarks
