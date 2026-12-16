import Akita.TupleClasses

/-! I0372. Positive powers and one slot per distinct public row. -/
namespace Akita.SupportProduct
open Finset FrequencyClasses TupleClasses Suffix
noncomputable section
variable {A F : Type*} [Field F] {d : ℕ}

def unionRuns (s : Finset ℕ) (b : ℕ → Multiset A) :=
  ∑ j ∈ s, (j+1) • b j

/--
id: F2565
from: [I0372, F2532, F2535, E02700]
keywords: [positive powers, frequency classes, multiset union, occurrence count]

Each occupied slot contributes one more copy than its assigned frequency.
-/
theorem join (s : Finset ℕ) (b : ℕ → Multiset A) :
    unionRuns s b = rows s b + hits s b := by
  simp only [unionRuns,rows,hits,succ_nsmul,sum_add_distrib]
  exact add_comm ..

/--
id: F2566
from: [I0372, F2533, F2565, E02700, E02701]
keywords: [lookup, permutation, support inclusion, distinct rows, pigeonhole, one product]

The distinct dictionary already consumes all available positions.
Agreement of the unions forces both original multiset identities.
-/
theorem separate (s : Finset ℕ) (b : ℕ → Multiset A) (D : Finset A) (k : Multiset A)
    (cap : (rows s b).card ≤ D.card) :
    unionRuns s b = D.val+k ↔ rows s b = D.val ∧ hits s b = k := by
  rw [join]
  refine ⟨fun h => ?_,fun ⟨p,q⟩ => by rw [p,q]⟩
  have inc : D.val ⊆ rows s b := by
    intro x hx
    have g := Multiset.mem_add.mpr (Or.inl hx : x ∈ D.val ∨ x ∈ k)
    rw [← h,Multiset.mem_add] at g
    exact g.elim id (covered s b _ _ rfl rfl x)
  have p := Multiset.eq_of_le_of_card_le ((Multiset.le_iff_subset D.nodup).mpr inc) cap
  rw [p] at h
  exact ⟨p.symm,add_left_cancel h⟩

/--
id: F2567
from: [I0372, F2531, F2533, F2565, F2566, E02700]
keywords: [positive powers, membership, exact lookup, honest assignments]

Membership in a finite dictionary is equivalent to a single such union
with at most one physical position per distinct row.
-/
theorem iffMember [DecidableEq A] (D : Finset A) (k : Multiset A) :
    (∀ x ∈ k, x ∈ D) ↔
      ∃ s b, (rows s b).card ≤ D.card ∧ unionRuns s b = D.val+k := by
  constructor
  · intro cover
    obtain ⟨p,q⟩ := honest D k cover
    refine ⟨D.image k.count,fun j => (D.filter fun x => k.count x=j).val,?_,?_⟩
    · rw [p,card_val]
    · rw [join,p,q]
  · rintro ⟨s,b,cap,h⟩
    obtain ⟨p,q⟩ := (separate s b D k cap).mp h
    exact covered s b D.val k p q

/--
id: F2568
from: [I0372, F2566, E02700]
keywords: [duplicate dictionary, counterexample, repeated row, invalid lookup]

Two identical public positions can leave a spare slot for an invalid key,
even with the right slot total, frequency total and full union.
-/
theorem duplicates :
    ∃ (D k : Multiset ℕ) (s : Finset ℕ) (b : ℕ → Multiset ℕ),
      (rows s b).card = D.card ∧ (hits s b).card = k.card ∧
      unionRuns s b = D+k ∧ ∃ a ∈ k, a ∉ D := by
  refine ⟨{0,0},{1},{0,1},fun j => {1-j},?_,?_,?_,1,by simp⟩
  · simp [rows]
  · simp [hits]
  · simp [join,rows,hits,add_comm]

/--
id: F2569
from: [I0372, F2542, F2565, E02700]
keywords: [tuple compression, positive exponents, product root, no division]

The single tuple test evaluates precisely the class roots raised
to the positive exponents. This covers poles that hit a factor.
-/
theorem powers (s : Finset ℕ) (b : ℕ → Bag F d) (r : Draw F d) :
    test (unionRuns s b) r = ∏ j ∈ s, test (b j) r ^ (j+1) := by
  have e (x y : Bag F d) : test (x+y) r = test x r * test y r := by simp [test]
  rw [join,e,(reuseRoots s b r).1,(reuseRoots s b r).2,← prod_mul_distrib]
  exact prod_congr rfl fun _ _ => (pow_succ' ..).symm

/--
id: F2570
from: [I0372, F2543, F2565, F2566, F2569, E02700]
keywords: [Schwartz-Zippel, two trials, product lookup, frequency classes, support inclusion]

The two fresh full challenge vectors incur a squared degree bound
for any failure of either original identity. No separate row tag loss.
-/
theorem risk [Fintype F] [DecidableEq F]
    (s : Finset ℕ) (b : ℕ → Bag F d) (D : Finset (Row F d)) (k : Bag F d)
    (cap : (rows s b).card ≤ D.card) (mass : (hits s b).card ≤ k.card)
    (wrong : rows s b ≠ D.val ∨ hits s b ≠ k)
    (acc : Finset (Draw F d × Draw F d))
    (pass : ∀ r ∈ acc, ∀ z ∈ ({r.1,r.2} : Finset (Draw F d)),
      (∏ j ∈ s, test (b j) z ^ (j+1)) = test D.val z * test k z) :
    bound (Q F * Q F) ((D.card+k.card)*(D.card+k.card)) acc := by
  have ne : unionRuns s b ≠ D.val+k := by
    intro eq
    have g := (separate s b D k cap).mp eq
    exact wrong.elim (fun n => n g.1) (fun n => n g.2)
  have eq (r) (hr : r ∈ acc) (z) (hz : z ∈ ({r.1,r.2} : Finset (Draw F d))) :
      test (unionRuns s b) z = test (D.val+k) z := by
    rw [powers,pass r hr z hz]
    simp [test]
  have h := twice _ _ ne acc fun r hr => ⟨eq r hr _ (by simp),eq r hr _ (by simp)⟩
  rw [join,Multiset.card_add,Multiset.card_add,card_val,
    max_eq_right (Nat.add_le_add cap mass)] at h
  exact h

end
end Akita.SupportProduct
