import Akita.TaggedProducts
import Akita.ShiftWork

/-! I0743. Fix the bit-column totals before one guarded query.
Separate bitness from the high-degree test of the actual words. -/
namespace Akita.BitColumns
open Finset TaggedProducts Polynomial ShiftWork Suffix
noncomputable section
variable {F I J : Type*} [Field F] [DecidableEq F]

def advertised (A k : ℕ) : Multiset F :=
  Multiset.replicate (A-k) 0 + Multiset.replicate k 1

def keys (s : Finset I) (a d : I → F) :=
  (s.filter fun i => 1 = d i).val.map a

def active (c : Finset J) (s : Finset I) (a : I → F) (d : J → I → F) (w : J → ℕ) :=
  ∑ j ∈ c, w j • keys s a (d j)

/--
id: F5546
from: [I0743, E05299]
keywords: [binary digits, count integrity, monic product, zero and one]

One column requires one known monomial in each of r and r−1.
Formal multiset equality enforces every digit and the number of ones.
-/
theorem column (s : Finset I) (a d : I → F) (k : ℕ)
    (same : s.val.map d = advertised s.card k) (z r : F) :
    (keys s a d).card = k ∧
    (∀ i ∈ s, d i = 0 ∨ d i = 1) ∧
    product (keys s a d) z = ∏ i ∈ s, (1+(z-a i-1)*d i) ∧
    product (s.val.map d) r = r^(s.card-k)*(r-1)^k := by
  have bit (i) (hi : i ∈ s) : d i = 0 ∨ d i = 1 := by
    have m : d i ∈ advertised s.card k := same ▸ Multiset.mem_map_of_mem d hi
    rcases Multiset.mem_add.mp m with m|m
    · exact Or.inl (Multiset.mem_replicate.mp m).2
    · exact Or.inr (Multiset.mem_replicate.mp m).2
  refine ⟨?_,bit,?_,?_⟩
  · have h := congrArg (Multiset.count (1:F)) same
    rw [Multiset.count_map] at h
    rw [keys, Multiset.card_map]
    simpa [advertised, Multiset.count_replicate] using h
  · unfold product keys
    rw [Multiset.map_map]
    change (∏ i ∈ s with 1 = d i, (z-a i)) = _
    rw [prod_filter]
    refine prod_congr rfl fun i hi => ?_
    rcases bit i hi with h|h <;> simp [h]
  · rw [same]
    simp [advertised,product]

/--
id: F5547
from: [I0743, F5546]
keywords: [binary multiplicity, unpadded degree, count tree, active keys]

Only the advertised weighted count pays degree once every column
passes the exact bit test. The powers need no expansion on device.
-/
theorem join (c : Finset J) (s : Finset I) (a : I → F) (d : J → I → F) (w k : J → ℕ)
    (same : ∀ j ∈ c, s.val.map (d j) = advertised s.card (k j)) (z : F) :
    (active c s a d w).card = ∑ j ∈ c, w j*k j ∧
    product (active c s a d w) z = ∏ j ∈ c, (∏ i ∈ s, (1+(z-a i-1)*d j i))^(w j) := by
  classical
  constructor
  · rw [active,Multiset.card_sum]
    exact sum_congr rfl fun j hj => by
      rw [Multiset.card_nsmul,(column s a (d j) _ (same j hj) z 0).1]
  · induction c using Finset.induction_on with
    | empty => simp [active,product]
    | @insert j c hj ih =>
      have prev := ih fun i hi => same i (mem_insert_of_mem hi)
      have cur := (column s a (d j) _ (same _ (mem_insert_self j c)) z 0).2.2.1
      rw [prod_insert hj,← prev,← cur,active,sum_insert hj]
      simp only [active,product,Multiset.map_add,Multiset.map_nsmul,
        Multiset.prod_add,Multiset.prod_nsmul]

/--
id: F5548
from: [I0743, F2285]
keywords: [fixed bags, equality roots, degree, one trial]

For different fixed multisets the passing points fit in one
degree-bounded set.
-/
theorem one {a b : Multiset F} (bad : a ≠ b) :
    ∃ u : Finset F, u.card ≤ max a.card b.card ∧
      ∀ z, product a z = product b z → z ∈ u := by
  let P := poly a - poly b
  have ne : P ≠ 0 := sub_ne_zero.mpr (mt (formal a b 0).1.mp bad)
  refine ⟨P.roots.toFinset,(Multiset.toFinset_card_le _).trans ((card_roots' P).trans ?_),?_⟩
  · have h := natDegree_sub_le (poly a) (poly b)
    rw [(formal a b 0).2.2,(formal b a 0).2.2] at h
    exact h
  · intro z hz
    rw [Multiset.mem_toFinset,mem_roots ne,IsRoot.def]
    unfold P
    rw [eval_sub,(formal a b z).2.1,(formal b a z).2.1,hz,sub_self]

/--
id: F5549
from: [I0743, F5547, F5548]
keywords: [monic count test, conditional degree, random pair, true comparisons]

One fixed bad column is enough. Otherwise charge exactly the degree
of the words. The accepted set must force the actual scalar tests.
-/
theorem risk [Fintype F] (c : Finset J) (s : Finset I) (a : I → F) (d : J → I → F)
    (w k : J → ℕ) (v : Multiset F) (cap : ∀ j ∈ c, k j ≤ s.card)
    (total : ∑ j ∈ c, w j*k j = v.card)
    (bad : ¬ ((∀ j ∈ c, s.val.map (d j) = advertised s.card (k j)) ∧ v = active c s a d w))
    (ok : Finset (F × F))
    (counts : ∀ x ∈ ok, ∀ j ∈ c,
      product (s.val.map (d j)) x.2 = x.2^(s.card-k j)*(x.2-1)^(k j))
    (words : ∀ x ∈ ok, product v x.1 =
      ∏ j ∈ c, (∏ i ∈ s, (1+(x.1-a i-1)*d j i))^(w j)) :
    ok.card ≤ max s.card v.card * Fintype.card F := by
  by_cases h : ∀ j ∈ c, s.val.map (d j) = advertised s.card (k j)
  · obtain ⟨u,size,okz⟩ := one (show v ≠ active c s a d w from fun e => bad ⟨h,e⟩)
    rw [(join c s a d w k h 0).1,total,max_self] at size
    have sub : ok ⊆ u ×ˢ univ := by
      intro x hx
      exact mem_product.mpr ⟨okz _ ((words x hx).trans (join c s a d w k h x.1).2.symm),mem_univ _⟩
    refine (card_le_card sub).trans ?_
    rw [card_product,card_univ]
    exact Nat.mul_le_mul_right _ (size.trans (le_max_right _ _))
  · push Not at h
    obtain ⟨j,hj,wrong⟩ := h
    obtain ⟨u,size,okr⟩ := one wrong
    simp only [Multiset.card_map, advertised, Multiset.card_add,Multiset.card_replicate,
      Finset.card_def] at size
    have hc : k j ≤ s.val.card := cap j hj
    rw [Nat.sub_add_cancel hc,max_self] at size
    have sub : ok ⊆ univ ×ˢ u := by
      intro x hx
      refine mem_product.mpr ⟨mem_univ _,okr _ ?_⟩
      rw [counts x hx j hj]
      simp [advertised,product]
    refine (card_le_card sub).trans ?_
    rw [card_product,card_univ,mul_comm]
    exact Nat.mul_le_mul_right _ (size.trans (le_max_left _ _))

omit [DecidableEq F] [Field F] in
/--
id: F5550
from: [I0743, F1333]
keywords: [work predicate, single query, 24 bits, local charge]

For this shape, 24 bits are necessary and sufficient for the
120-bit price test on the degree bound, in the ideal query model.
-/
theorem price (ok : Finset (F × F)) [Fintype F] (q : Fintype.card F = order)
    (okbound : ok.card ≤ max 1114112 (2^31) * Fintype.card F) :
    ¬ priced order (2^31) 120 23 ∧ bound (2^120) 1 (allowed ok 24) := by
  refine ⟨by unfold priced order; decide, protect ok (q := order) (d := 2^31) ?_ (by decide) (by unfold priced order; decide)⟩
  rw [bound,Fintype.card_prod,q]
  rw [q, show max 1114112 (2^31) = 2^31 by decide] at okbound
  rw [← mul_assoc]
  exact Nat.mul_le_mul_right _ okbound

omit [DecidableEq F] in
/--
id: F5551
from: [I0743, E05299]
keywords: [count endpoint, interpolation, mixed affine digit, signed opening]

The count terminal is still affine in the single signed digit.
-/
theorem endpoint (u z r a d : F) :
    (1-u)*(1+(z-a-1)*d)+u*(r-d) =
    (1-u)+u*r+d*((1-u)*(z-a-1)-u) := by ring

end
end Akita.BitColumns
