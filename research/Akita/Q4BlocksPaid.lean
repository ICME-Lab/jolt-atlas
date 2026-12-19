import Akita.Q4GateMean

/-! I0815. Combine the actual visits of the indexed levels
with the earlier ordinary cost accounting. -/
namespace Akita.Q4BlocksPaid
open Q4Bundle Q4Visits Q4System Q4Guarded Q4GateMean Finset
open scoped Classical
noncomputable section

variable {X Ω : Type} {v : Mode} {f : X → ℕ} (g : Ω → History v f)

structure Receipt (g : Ω → History v f) where
  K : Type
  R : Type
  keys : Fintype K
  z : Ω ≃ R × (K → Work)
  t : R → Trace K
  l : K → Level
  plain : Ω → Finset X
  cover : Ω → K → Finset X
  subset : ∀ x, plain x ⊆ (g x).asked
  cheap : ∀ x, (g x).cheap ⊆ plain x
  routed : ∀ x, (g x).asked \ plain x ⊆ (live z t l x).biUnion (cover x)
  cost : ∀ x i, i ∈ (g x).asked \ plain x → f i≤1
  width : ∀ x j, j ∈ live z t l x → (cover x j).card≤Q4Bundle.width (l j)

attribute [instance] Receipt.keys

variable {g} (p : Receipt g)
def folds (x : Ω) := (probe p.z p.t x).card
def calls (x : Ω) := (p.plain x).card+folds p x

/--
id: F6789
from: [I0815, F6597, F6781, F6787]
keywords: [forwarded streams, coordinate budget, partial vector, successful guard]

All sent indexed entries are covered by successful nonce
keys. The covering sets can depend on the actual run.
-/
theorem indexed (x : Ω) :
    (∑ i ∈ (g x).asked \ p.plain x, f i)≤bill p.z p.t p.l x := by
  have h : (∑ i ∈ (g x).asked \ p.plain x, f i)≤((g x).asked \ p.plain x).card := by
    simpa only [sum_const,smul_eq_mul,mul_one] using
      sum_le_sum (s:=((g x).asked \ p.plain x)) (p.cost x)
  exact h.trans ((card_le_card (p.routed x)).trans
    (card_biUnion_le.trans (sum_le_sum (p.width x))))

/--
id: F6790
from: [I0815, F6606, F6772, F6789]
keywords: [nonindexed address, mandatory checks, slack, verifier queries]

Only the ordinary visits supply credit for the verifier.
The entire indexed debit remains on the right.
-/
theorem cost (x : Ω) :
    charge (g x)≤232*(p.plain x).card+bill p.z p.t p.l x := by
  have a : (∑ i ∈ p.plain x, f i)+231*(g x).cheap.card≤232*(p.plain x).card := by
    rw [← sum_sdiff (p.cheap x) (f:=f),add_assoc]
    have s : (∑ i ∈ p.plain x \ (g x).cheap, f i)≤
        (p.plain x \ (g x).cheap).card*232 := by
      simpa using sum_le_sum (s:=p.plain x \ (g x).cheap)
        fun i hi => (g x).rate i (p.subset x (mem_sdiff.mp hi).1)
    have l : (∑ i ∈ (g x).cheap, f i)≤(g x).cheap.card := by
      simpa using sum_le_sum (s:=(g x).cheap) (g x).cut
    rw [card_sdiff_of_subset (p.cheap x)] at s
    have := card_le_card (p.cheap x)
    omega
  unfold charge
  refine (Nat.le_add_right _ (∑ i ∈ (g x).asked ∩ (g x).final, f i)).trans ?_
  rw [sum_union_inter,← sum_sdiff (p.subset x) (f:=f),add_assoc,add_comm]
  exact Nat.add_le_add ((Nat.add_le_add_left (paid _) _).trans a) (indexed p x)

variable [Fintype Ω]

/--
id: F6791
from: [I0815, F6788, F6790]
keywords: [expected charges, adaptive split, first ordinary probe, fold vector]

The two cost components are separated in expectation.
All sums refer to the original experiment before selection.
-/
theorem mixed :
    8*(∑ x, charge (g x))≤8*232*(∑ x, (p.plain x).card)+13*∑ x, folds p x := by
  have h := Nat.mul_le_mul_left 8 (sum_le_sum (s:=univ) (fun i _ => cost p i))
  rw [sum_add_distrib,← mul_sum,mul_add,← mul_assoc] at h
  exact h.trans (Nat.add_le_add_left (aggregate p.z p.t p.l) _)

/--
id: F6792
from: [I0815, F6608, F6791]
keywords: [author budget, full vector, initial queries, expected debit]

Allow one author call to return a whole fold vector.
-/
theorem total : (∑ x, charge (g x))≤232*∑ x, calls p x := by
  unfold calls
  rw [sum_add_distrib,mul_add]
  have h := mixed p
  omega

end
end Akita.Q4BlocksPaid
