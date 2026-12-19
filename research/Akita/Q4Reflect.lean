import Akita.Q4Recode

/-! I0798. Certify Boolean entries without transmitting their sum.
Every digit contributes itself and its complement. -/
namespace Akita.Q4Reflect
open Q4Field Q4Bucket BitColumns TaggedProducts Finset
open scoped Q4Field
noncomputable section
variable {I : Type} (s : Finset I) (f : I → Base)
def inputs := s.val.map (inc ∘ f)+s.val.map (fun i => 1-inc (f i))
def targets (n : ℕ) : Multiset E :=
  Multiset.replicate n 0+Multiset.replicate n 1
def matchesAt (r : E) :=
  (∏ i ∈ s, (r-inc (f i)))*(∏ i ∈ s, (r-(1-inc (f i))))=(r*(r-1))^s.card

/--
id: F6306
from: [I0798, F5546, F5917, E05634]
keywords: [complemented column, binary, monic, no population]

A single occurrence of any nonbit prevents formal equality.
The population of ones is not needed.
-/
theorem force (h : inputs s f=targets s.card) (i : I) (a : i ∈ s) : bit (f i) := by
  have t : inc (f i) ∈ inputs s f := Multiset.mem_add.mpr
    (.inl (Multiset.mem_map.mpr ⟨i,mem_val.mpr a,rfl⟩))
  rw [h,targets] at t
  rcases Multiset.mem_add.mp t with r|r
  · exact .inl (constants.1 ((Multiset.mem_replicate.mp r).2.trans (map_zero inc).symm))
  exact .inr (constants.1 ((Multiset.mem_replicate.mp r).2.trans (map_one inc).symm))

/--
id: F6307
from: [I0798, F6306]
keywords: [complementary products, degree, two leaves, population free]

The two products checked by the reader are the monic test of
the augmented multiset, including at zero and one.
-/
theorem monic (r : E) :
    matchesAt s f r ↔ product (inputs s f) r=product (targets s.card) r := by
  simp only [matchesAt,inputs,targets,product,Multiset.map_add,Multiset.prod_add,
    Multiset.map_map,Multiset.map_replicate,Multiset.prod_replicate,sub_zero,mul_pow,
    Function.comp_def]
  rfl

/--
id: F6308
from: [I0798, F6307]
keywords: [zero one, complements, complete product, arbitrary pole]

The verifier equality holds for every valid column.
-/
theorem passes (h : ∀ i ∈ s, bit (f i)) (r : E) : matchesAt s f r := by
  rw [matchesAt,← prod_mul_distrib,← prod_const]
  refine prod_congr rfl fun i hi => ?_
  rcases h i hi with u|u <;> simp [u,mul_comm]

/--
id: F6309
from: [I0798, F5548, F6306, F6307]
keywords: [first nonbit, paired column, exceptional set, degree]

The exceptional set costs at most twice the alphabet size.
Select the defective column before taking the common sample.
-/
theorem bad (h : ¬∀ i ∈ s, bit (f i)) :
    ∃ u : Finset E, u.card≤2*s.card ∧ ∀ r, matchesAt s f r → r ∈ u := by
  obtain ⟨u,t,q⟩ := BitColumns.one (show inputs s f≠targets s.card from fun g => h (force s f g))
  refine ⟨u,?_,fun r e => q r ((monic s f r).mp e)⟩
  simpa only [inputs,targets,Multiset.card_add,Multiset.card_map,Multiset.card_replicate,
    max_self,two_mul,Finset.card_def] using t

end
end Akita.Q4Reflect
