import Akita.AnchorPadding

/-! I0367. A permutation of a public dictionary arranged
by frequency replaces the count planes of a grand product. -/
namespace Akita.FrequencyClasses
open Finset TaggedProducts
noncomputable section
variable {A F : Type*} [Field F]

def rows (s : Finset ℕ) (b : ℕ → Multiset A) := ∑ j ∈ s, b j
def hits (s : Finset ℕ) (b : ℕ → Multiset A) := ∑ j ∈ s, j • b j

/--
id: F2531
from: [I0367, F2463, E02678, E02679]
keywords: [frequency classes, permutation, honest counts, multiset, lookup table]

Arrange the entire public domain by the true number of
occurrences. One copy of a key suffices even for count zero.
-/
theorem honest [DecidableEq A] (D : Finset A) (k : Multiset A)
    (cover : ∀ x ∈ k, x ∈ D) :
    let s := D.image k.count
    let b := fun j => (D.filter fun x => k.count x=j).val
    rows s b = D.val ∧ hits s b = k := by
  let s := D.image k.count
  have into : ∀ i ∈ D, k.count i ∈ s := fun i hi => mem_image_of_mem _ hi
  constructor
  · simpa [rows,s,sum_multiset_singleton] using
      sum_fiberwise_of_maps_to into (fun x => ({x} : Multiset A))
  · refine Eq.trans ?_ (AnchorPadding.counts D k cover)
    unfold hits AnchorPadding.bag
    rw [← sum_fiberwise_of_maps_to into]
    refine sum_congr rfl fun j _ => ?_
    dsimp only
    rw [← sum_multiset_singleton,smul_sum]
    apply sum_congr rfl
    intro i hi
    rw [Multiset.nsmul_singleton,(mem_filter.mp hi).2]

/--
id: F2532
from: [I0367, E02679]
keywords: [permutation, histogram mass, metadata, lookup table]

The public lengths give both degrees before the field draws.
-/
theorem sizes (s : Finset ℕ) (b : ℕ → Multiset A) :
    (rows s b).card = ∑ j ∈ s, (b j).card ∧
    (hits s b).card = ∑ j ∈ s, j*(b j).card := by
  simp [rows,hits,Multiset.card_sum,Multiset.card_nsmul]

/--
id: F2533
from: [I0367, F2531, E02679]
keywords: [frequency classes, exact membership, permutation, repeated keys]

A permutation identity and a powered identity together exclude
every missing key, even when the public dictionary has duplicates.
-/
theorem covered (s : Finset ℕ) (b : ℕ → Multiset A) (D k : Multiset A)
    (perm : rows s b = D) (eq : hits s b = k) :
    ∀ a ∈ k, a ∈ D := by
  rw [← eq,← perm]
  intro a ha
  obtain ⟨j,hj,h⟩ := Multiset.mem_sum.mp ha
  exact Multiset.mem_sum.mpr ⟨j,hj,(Multiset.mem_nsmul.mp h).2⟩

/--
id: F2534
from: [I0367, F2532, F2533, E02679]
keywords: [frequency classes, unique dictionary, occurrence count, multiplicity]

For a key with a unique table position its class must be
its exact multiplicity in the occurrence bag.
-/
theorem exactCount [DecidableEq A] (s : Finset ℕ) (b : ℕ → Multiset A)
    (D k : Multiset A) (perm : rows s b = D) (eq : hits s b = k)
    (j : ℕ) (hj : j ∈ s) (a : A) (ha : a ∈ b j) (one : D.count a = 1) :
    k.count a = j := by
  rw [← perm,rows,← add_sum_erase _ _ hj,Multiset.count_add] at one
  have pos : 0 < (b j).count a := Multiset.count_pos.mpr ha
  have gone : a ∉ rows (s.erase j) b := by
    intro h
    have q := Multiset.count_pos.mpr h
    unfold rows at q
    omega
  have no : a ∉ hits (s.erase j) b := fun h => gone
    (covered (s.erase j) b _ _ rfl rfl a h)
  unfold hits at no
  rw [← eq,hits,← add_sum_erase _ _ hj,Multiset.count_add,
    Multiset.count_nsmul,Multiset.count_eq_zero_of_notMem no]
  rw [show (b j).count a = 1 by omega,mul_one,add_zero]

/--
id: F2535
from: [I0367, F2285, F2467, E02679]
keywords: [multiset product, powered root, shared leaves, permutation, frequency classes]

Use each bucket root once with exponent one and once with
the common public multiplicity, including when that power is zero.
-/
theorem reuse (s : Finset ℕ) (b : ℕ → Multiset F) (z : F) :
    product (rows s b) z = ∏ j ∈ s, product (b j) z ∧
    product (hits s b) z = ∏ j ∈ s, product (b j) z ^ j := by
  induction s using Finset.induction_on with
  | empty => simp [product,rows,hits]
  | @insert i s hi ih =>
    rw [prod_insert hi,prod_insert hi,← ih.1,← ih.2]
    simp [product,rows,hits,hi,Multiset.map_nsmul,Multiset.prod_nsmul]

def accepts (s : Finset ℕ) (b : ℕ → Multiset F) (D k : Multiset F) (z : F) :=
  (∏ j ∈ s, product (b j) z) = product D z ∧
  (∏ j ∈ s, product (b j) z ^ j) = product k z

/--
id: F2536
from: [I0367, F2286, F2532, F2535, E02679]
keywords: [two trials, shared poles, permutation, grand product, soundness]

Fix the dictionary, metadata, keys and all classes before
both draws. One wrong identity suffices for the squared loss.
-/
theorem risk (s : Finset ℕ) (b : ℕ → Multiset F) (D k : Multiset F)
    (size : (rows s b).card = D.card) (mass : (hits s b).card = k.card)
    (wrong : rows s b ≠ D ∨ hits s b ≠ k) (acc : Finset (F × F))
    (pass : ∀ z ∈ acc, accepts s b D k z.1 ∧ accepts s b D k z.2) :
    acc.card ≤ max D.card k.card ^ 2 := by
  simp only [accepts,← (reuse s b _).1,← (reuse s b _).2] at pass
  rcases wrong with ne | ne
  · apply (two ne acc (fun z h => ⟨(pass z h).1.1,(pass z h).2.1⟩)).trans
    rw [size,max_self]
    exact Nat.pow_le_pow_left (le_max_left _ _) _
  · apply (two ne acc (fun z h => ⟨(pass z h).1.2,(pass z h).2.2⟩)).trans
    rw [mass,max_self]
    exact Nat.pow_le_pow_left (le_max_right _ _) _

/--
id: F2537
from: [I0367, E02678]
keywords: [count classes, frequency spectrum, sparse exponents, distinct positive integers]

The first r positive integers minimize the sum of r distinct
positive multiplicities.
-/
theorem triangle (s : Finset ℕ) (pos : ∀ j ∈ s, 0 < j) :
    s.card*(s.card+1) ≤ 2*∑ j ∈ s, j := by
  induction s using Finset.induction_on_max with
  | empty => simp
  | insert a s h ih =>
    have ne : a ∉ s := fun ha => (lt_irrefl a) (h a ha)
    have old : ∀ j ∈ s, 0<j := fun j hj => pos j (mem_insert_of_mem hj)
    have cap : s.card < a := by
      have sub : insert 0 s ⊆ range a := by
        intro x hx
        rcases mem_insert.mp hx with e | e
        · subst x
          exact mem_range.mpr (pos _ (mem_insert_self ..))
        · exact mem_range.mpr (h x e)
      have z : 0 ∉ s := fun hz => (lt_irrefl _) (old 0 hz)
      have c := card_le_card sub
      rw [card_insert_of_notMem z,card_range] at c
      exact c
    rw [card_insert_of_notMem ne,sum_insert ne]
    specialize ih old
    nlinarith

/--
id: F2538
from: [I0367, F2532, F2537, E02678]
keywords: [frequency distribution, number of buckets, square root bound, metadata]

At most one extra zero-frequency class is needed. The bound
uses the mass of the real entries without a maximum frequency.
-/
theorem price (s : Finset ℕ) (b : ℕ → Multiset A)
    (live : ∀ j ∈ s, 0 < (b j).card) :
    (s.erase 0).card * ((s.erase 0).card + 1) ≤ 2*(hits s b).card := by
  rw [(sizes s b).2]
  apply (triangle (s.erase 0) fun j hj => Nat.pos_of_ne_zero (mem_erase.mp hj).1).trans
  apply Nat.mul_le_mul_left
  apply (sum_le_sum_of_subset_of_nonneg (erase_subset 0 s) (fun _ _ _ => Nat.zero_le _)
    (f := fun i : ℕ => i)).trans
  exact sum_le_sum fun i hi => Nat.le_mul_of_pos_right _ (live i hi)

end
end Akita.FrequencyClasses
