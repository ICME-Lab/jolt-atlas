import Akita.RadixProduct

/-! I0354. A fixed-length list of B-fold occurrences plus a
single short correction at an allowed anchor. -/
namespace Akita.AnchorPadding
open Finset
variable {A F : Type*} {B : ℕ}

def bag (D : Finset A) (n : A → ℕ) := ∑ a ∈ D, Multiset.replicate (n a) a
def low (D : Finset A) (n : A → ℕ) (B : ℕ) := bag D (fun a => n a%B)
def high (D : Finset A) (n : A → ℕ) (B : ℕ) := bag D (fun a => n a/B)

/--
id: F2463
from: [I0354, F2447, E02630]
keywords: [multiplicities, histogram reconstruction, duplicate keys, listed occurrences]

The count vector on a covering finite dictionary reconstructs
the entire occurrence multiset. -/
theorem counts [DecidableEq A] (D : Finset A) (k : Multiset A)
    (cover : ∀ a ∈ k, a ∈ D) : bag D k.count=k := by
  apply Multiset.ext.mpr
  intro a
  have h (s : Finset A) : (bag s k.count).count a = ∑ i ∈ s, if i=a then k.count i else 0 := by
    induction s using Finset.induction_on with
    | empty => simp [bag]
    | @insert i s hi ih =>
      rw [bag,sum_insert hi,Multiset.count_add,Multiset.count_replicate,sum_insert hi]
      exact congrArg (_+·) ih
  by_cases ha : a ∈ D
  · simp [h,ha]
  · have ne : a ∉ k := fun g => ha (cover _ g)
    rw [h]
    simp [ha,Multiset.count_eq_zero_of_notMem ne]

/--
id: F2464
from: [I0354, F2039, E02630]
keywords: [unsigned remainder, integer multiplicity, radix, histogram split]

Use full floor quotients only for the list. The low side never
requires an extra sign bit. -/
theorem split (D : Finset A) (n : A → ℕ) (B : ℕ) :
    low D n B + B • high D n B=bag D n ∧
    (low D n B).card=∑ a ∈ D, n a%B := by
  constructor
  · unfold low high bag
    rw [Finset.smul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by
      rw [Multiset.nsmul_replicate,← Multiset.replicate_add,Nat.mod_add_div]
  · simp [low,bag,Multiset.card_sum]

/--
id: F2465
from: [I0354, F2464, E02630]
keywords: [padding bound, repeated entries, fixed list length, address histogram]

Fewer than M correction entries fill every dictionary of M
keys to the same list length at a fixed occurrence count. -/
theorem length (D : Finset A) (n : A → ℕ) (h : 0<B) (non : D.Nonempty) :
    (low D n B).card/B < D.card ∧
    (low D n B).card/B+(high D n B).card=(bag D n).card/B := by
  obtain ⟨g,c⟩ := split D n B
  constructor
  · rw [c,Nat.div_lt_iff_lt_mul h]
    simpa using Finset.sum_lt_sum_of_nonempty (f:=fun i => n i%B)
      (g:=fun _ => B) non (fun i _ => Nat.mod_lt _ h)
  · rw [← g,Multiset.card_add,Multiset.card_nsmul,Nat.add_mul_div_left _ _ h]

/--
id: F2466
from: [I0354, F2463, F2464, F2465, E02630]
keywords: [anchor padding, bounded high list, histogram completeness, worst case]

Every covered multiset has a list of exactly floor(N/B)
addresses, even if all occurrences are different or all coincide. -/
theorem complete [DecidableEq A] (D : Finset A) (k : Multiset A) (h : 0<B)
    (a : A) (ha : a ∈ D) (cover : ∀ x ∈ k, x ∈ D) :
    ∃ (L : Multiset A) (p : ℕ), L.card=k.card/B ∧ p<D.card ∧
      (∀ x ∈ L, x ∈ D) ∧
      k+Multiset.replicate (B*p) a=low D k.count B+B • L := by
  let p := (low D k.count B).card/B
  have e := counts D k cover
  have t := length D k.count h ⟨a,ha⟩
  refine ⟨Multiset.replicate p a+high D k.count B,p,?_,t.1,?_,?_⟩
  · rw [Multiset.card_add,Multiset.card_replicate,← t.2.trans (congrArg (fun m => m.card/B) e)]
  · intro x hx
    rcases Multiset.mem_add.mp hx with r|r
    · exact (Multiset.mem_replicate.mp r).2 ▸ ha
    · obtain ⟨i,hi,hx⟩ := Multiset.mem_sum.mp r
      exact (Multiset.mem_replicate.mp hx).2 ▸ hi
  · rw [smul_add,Multiset.nsmul_replicate,add_comm (Multiset.replicate ..) (B • _),
      ← add_assoc,(split D k.count B).1,e]

/--
id: F2467
from: [I0354, F2466, F2285, E02630]
keywords: [grand product, powered address, anchor correction, repeated roots]

A single product over the listed addresses suffices. Only its
root needs exponent B, not the individual tree nodes. -/
theorem roots [Field F] (k r L : Multiset F) (a z : F) (B p : ℕ)
    (matchKeys : k+Multiset.replicate (B*p) a=r+B • L) :
    TaggedProducts.product k z * (z-a)^(B*p) =
    TaggedProducts.product r z * (TaggedProducts.product L z)^B := by
  simpa [TaggedProducts.product,Multiset.map_nsmul,Multiset.prod_nsmul] using congrArg (fun m => TaggedProducts.product m z) matchKeys

end Akita.AnchorPadding
