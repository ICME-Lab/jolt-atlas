import Akita.VirtualMarks

/-! I0752. A nonzero mark identifies a list record. Its claimed
destination can be repeated or outside the dense domain. -/
namespace Akita.OrdinalMarks
open Finset
noncomputable section

variable {I J B F : Type*} [DecidableEq I] [AddCommMonoid B]

def scatter (t : Finset J) (p : J → I) (h : J → B) (i : I) :=
  ∑ j ∈ t with p j = i, h j

def left (s : Finset I) (g : I → B) (t : Finset J) (p : J → I) (h : J → B) :=
  s.val.map fun i => (g i, scatter t p h i)

def right (t : Finset J) (h b : J → B) (d : Multiset B) :=
  (t.val.map fun j => (b j, h j)) + d.map (fun x => (x, 0))

/--
id: F5590
from: [I0752, F5538]
keywords: [scatter, totalized read, malformed address, record mark, zero extension]

A verifier using a zero-extended read can use this identity even
before validity or injectivity of the addresses is established.
-/
theorem projection [Semiring F] (s : Finset I) (t : Finset J)
    (p : J → I) (h : J → B) (e : B →+ F) (q : I → F) :
    ∑ i ∈ s, q i * e (scatter t p h i) =
      ∑ j ∈ t, (if p j ∈ s then q (p j) else 0) * e (h j) := by
  calc
    _ = ∑ i ∈ s, ∑ j ∈ t, if p j = i then q i * e (h j) else 0 := by
      apply sum_congr rfl
      intro i _
      rw [scatter,map_sum,mul_sum,sum_filter]
    _ = _ := by
      rw [sum_comm]
      exact sum_congr rfl fun j _ => by simp [ite_mul]

/--
id: F5591
from: [I0752, F5539]
keywords: [support count, list cardinality, nonzero ordinal, domain check, collision]

Neither valid destinations nor unique marks are required a priori.
Cardinality alone puts the image in the domain and forces injectivity.
-/
theorem addresses (s : Finset I) (g : I → B) (t : Finset J) (p : J → I)
    (h b : J → B) (d : Multiset B) (nz : ∀ j ∈ t, h j ≠ 0)
    (eq : left s g t p h = right t h b d) :
    (∀ j ∈ t, p j ∈ s) ∧ Set.InjOn p ↑t := by
  classical
  let active (x : B × B) := x.2 ≠ 0
  have kept := congrArg (fun a => (Multiset.filter active a).card) eq
  have all : Multiset.filter (fun j => h j ≠ 0) t.val = t.val :=
    Multiset.filter_eq_self.mpr nz
  have none : Multiset.filter (fun _ : B => (0:B) ≠ 0) d = 0 :=
    Multiset.filter_eq_nil.mpr (by simp)
  simp only [left, right, Multiset.filter_add, Multiset.filter_map,
    active, Function.comp_def, all, none, Multiset.map_zero, add_zero, Multiset.card_map] at kept
  let live := {i ∈ s | scatter t p h i ≠ 0}
  have n : live.card = t.card := kept
  have sub : live ⊆ t.image p := by
    intro i hi
    by_contra no
    have empty : (t.filter fun j => p j = i) = ∅ :=
      filter_eq_empty_iff.mpr fun j hj e => no (mem_image.mpr ⟨j,hj,e⟩)
    exact (mem_filter.mp hi).2 (by simp [scatter,empty])
  have full : live = t.image p := eq_of_subset_of_card_le sub (n ▸ card_image_le)
  refine ⟨fun j hj => ?_, card_image_iff.mp ?_⟩
  · have good : p j ∈ live := full.symm ▸ mem_image_of_mem p hj
    exact (mem_filter.mp good).1
  · exact full ▸ n

/--
id: F5592
from: [I0752, F5540, F5591]
keywords: [record ordinal, silent tail, multiset equality, authentication]

Distinct marks only on the records force their exact labels and
put every other site's label in the supplied tail.
-/
theorem decode (s : Finset I) (g : I → B) (t : Finset J) (p : J → I)
    (h b : J → B) (d : Multiset B) (nz : ∀ j ∈ t, h j ≠ 0) (unique : Set.InjOn h ↑t)
    (eq : left s g t p h = right t h b d) :
    (∀ j ∈ t, p j ∈ s) ∧ VirtualMarks.agrees s g t p b d := by
  classical
  obtain ⟨ok,inj⟩ := addresses _ _ _ _ _ _ _ nz eq
  have mem (i : I) (hi : i ∈ s) : (g i, scatter t p h i) ∈ right t h b d := by
    rw [← eq]
    exact Multiset.mem_map.mpr ⟨i,hi,rfl⟩
  refine ⟨ok,inj,?_,?_⟩
  · intro j hj
    have single : scatter t p h (p j) = h j := by
      unfold scatter
      refine sum_eq_single_of_mem j (mem_filter.mpr ⟨hj,rfl⟩) ?_
      intro k hk ne
      exact (ne (inj (mem_filter.mp hk).1 hj (mem_filter.mp hk).2)).elim
    have m := mem _ (ok _ hj)
    rw [single,right,Multiset.mem_add] at m
    rcases m with m|m
    · obtain ⟨k,hk,e⟩ := Multiset.mem_map.mp m
      have q := unique hk hj (congrArg Prod.snd e)
      subst k
      exact (congrArg Prod.fst e).symm
    · obtain ⟨_,_,e⟩ := Multiset.mem_map.mp m
      exact (nz _ hj (congrArg Prod.snd e).symm).elim
  · intro i hi miss
    have none : (t.filter fun j => p j = i) = ∅ :=
      filter_eq_empty_iff.mpr fun j hj e => miss (mem_image.mpr ⟨j,hj,e⟩)
    have m := mem i hi
    rw [show scatter t p h i = 0 by simp [scatter,none],right,Multiset.mem_add] at m
    rcases m with m|m
    · obtain ⟨k,hk,e⟩ := Multiset.mem_map.mp m
      exact (nz _ hk (congrArg Prod.snd e)).elim
    · obtain ⟨x,hx,e⟩ := Multiset.mem_map.mp m
      exact (show x = g i from congrArg Prod.fst e) ▸ hx

/--
id: F5593
from: [I0752, F5541, F5592, F2286]
keywords: [malformed destination, two poles, finite exception set, injection]

Include a bad address among the rejected conditions. Both
polynomial tests must correspond to the same fixed data.
-/
theorem risk [Field F] (s : Finset I) (g : I → B) (t : Finset J) (p : J → I)
    (h b : J → B) (d : Multiset B) (nz : ∀ j ∈ t, h j ≠ 0) (unique : Set.InjOn h ↑t)
    (bad : ¬ ((∀ j ∈ t, p j ∈ s) ∧ VirtualMarks.agrees s g t p b d))
    (pack : B × B → F) (one : Function.Injective pack) (ok : Finset (F × F))
    (force : ∀ z ∈ ok, ∀ x ∈ ({z.1,z.2} : Set F),
      TaggedProducts.product ((left s g t p h).map pack) x =
      TaggedProducts.product ((right t h b d).map pack) x) :
    ok.card ≤ max s.card (t.card + d.card) ^ 2 := by
  have diff : (left s g t p h).map pack ≠ (right t h b d).map pack :=
    fun e => bad (decode _ _ _ _ _ _ _ nz unique (Multiset.map_injective one e))
  have result := TaggedProducts.two diff ok
    (fun z hz => ⟨force z hz z.1 (by simp),force z hz z.2 (by simp)⟩)
  simpa [left,right] using result

/--
id: F5594
from: [I0752, F5542, F5592]
keywords: [vanishing labels, sparse query, no prior range proof, exact weighted sum]

Any use vanishing on the entire tail agrees on the dense and
retained records. The address proof is part of the hypothesis on
the multisets.
-/
theorem discharge {R : Type*} [AddCommMonoid R] (s : Finset I) (g : I → B)
    (t : Finset J) (p : J → I) (h b : J → B) (d : Multiset B)
    (nz : ∀ j ∈ t, h j ≠ 0) (unique : Set.InjOn h ↑t)
    (eq : left s g t p h = right t h b d) (use : I → B → R)
    (silent : ∀ i ∈ s, ∀ x ∈ d, use i x = 0) :
    ∑ i ∈ s, use i (g i) = ∑ j ∈ t, use (p j) (b j) := by
  obtain ⟨valid,inj,same,rest⟩ := decode _ _ _ _ _ _ _ nz unique eq
  calc
    _ = ∑ i ∈ t.image p, use i (g i) :=
      (sum_subset (image_subset_iff.mpr valid) fun i hi miss => silent i hi _ (rest i hi miss)).symm
    _ = _ := by
      rw [sum_image inj]
      exact sum_congr rfl fun j hj => by rw [same j hj]

/--
id: F5595
from: [I0752]
keywords: [four consecutive marks, affine address, low two coordinates, factorization]

The folded mark of one full block only needs the ordinal and the
two low challenges. The high factor is completely arbitrary.
-/
theorem low [CommRing F] (q j r s : F) :
    q*((1-s)*((1-r)*(4*j+1)+r*(4*j+2)) + s*((1-r)*(4*j+3)+r*(4*j+4))) =
    q*(4*j+1+r+2*s) := by ring

/--
id: F5596
from: [I0752]
keywords: [nonzero ordinal, injective block code, field embedding, slab size]

A record and its lane have a unique natural code. Embedding the
closed interval from 0 to 4n injectively suffices to keep this
code different from the encoding of zero.
-/
theorem code {n i j k l : ℕ} (hi : i<n) (hj : j<n) (hk : k<4) (hl : l<4)
    (e : ℕ → B) (one : Set.InjOn e (Set.Iic (4*n))) (zero : e 0 = 0) :
    e (4*i+k+1) ≠ 0 ∧ (e (4*i+k+1) = e (4*j+l+1) ↔ i=j ∧ k=l) := by
  have fin (u : ℕ) (hu : u ≤ 4*n) : u ∈ Set.Iic (4*n) := hu
  constructor
  · intro bad
    have := one (fin (4*i+k+1) (by omega)) (fin 0 (by omega)) (bad.trans zero.symm)
    omega
  · constructor
    · intro same
      have := one (fin (4*i+k+1) (by omega)) (fin (4*j+l+1) (by omega)) same
      omega
    · rintro ⟨rfl,rfl⟩
      rfl

end
end Akita.OrdinalMarks
