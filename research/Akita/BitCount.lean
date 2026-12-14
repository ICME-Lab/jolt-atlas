import Akita.BitFold
import Mathlib.Data.Finset.Powerset

/-! A sign source and a fixed odd witness. Each entry of the sign cube
contributes exactly once to each destination. Other outputs may depend on
the very same cube. No distribution of the witness is required. -/

namespace Akita.BitCount
open Finset

def tail (n k : ℕ) := ∑ j ∈ range (n+1), Nat.choose n (k+j)

/--
id: F0144
from: [I0075, F0047]
keywords: [Boolean Fold, binomial tail, geometric bound]

Geometric upper bound from the ratio of successive binomial layers.
-/
theorem ratio (n k : ℕ) (lo : k ≤ n) (hi : n ≤ 2*k+1) :
    tail n k * (2*k+1-n) ≤ Nat.choose n k * (k+1) := by
  suffices aux : ∀ m j : ℕ, k ≤ j →
      (∑ i ∈ range m, Nat.choose n (j+i)) * (2*k+1-n) ≤ Nat.choose n j * (k+1) from
    aux (n+1) k le_rfl
  intro m
  induction m with
  | zero => simp
  | succ m ih =>
    intro j le
    rw [sum_range_succ', Nat.add_zero, Nat.add_mul]
    rw [show (fun i => Nat.choose n (j+(i+1))) = (fun i => Nat.choose n (j+1+i))
        from funext fun i => congrArg (Nat.choose n) (by omega)]
    have hnext : Nat.choose n (j+1) * (k+1) ≤ Nat.choose n j * (n-k) := by
      calc
        _ ≤ Nat.choose n (j+1) * (j+1) := Nat.mul_le_mul_left _ (by omega)
        _ = Nat.choose n j * (n-j) := Nat.choose_succ_right_eq _ _
        _ ≤ _ := Nat.mul_le_mul_left _ (by omega)
    refine (Nat.add_le_add_right ((ih (j+1) (by omega)).trans hnext) _).trans ?_
    rw [← Nat.mul_add, show n-k + (2*k+1-n) = k+1 by omega]

variable {I : Type*} [Fintype I]

def hits (x s : I → Bool) := univ.filter fun i => x i = s i
def spin (b : Bool) : ℤ := if b then 1 else -1

/--
id: F0145
from: [I0075, F0140]
keywords: [Boolean Fold, binomial tail, halving]

Dividing the odd encoding's Fold by two loses no information
when the number of terms is even. Wrap signs are absorbed into x.
-/
theorem halve (x s : I → Bool) {m : ℕ} (even : Fintype.card I = 2*m) :
    (∑ i, spin (x i) * spin (s i)) = 2 * (((hits x s).card : ℤ) - m) := by
  have e (i : I) : spin (x i) * spin (s i) = 2 * (if x i = s i then 1 else 0) - 1 := by
    cases x i <;> cases s i <;> decide
  simp only [e, sum_sub_distrib, ← mul_sum, sum_boole, sum_const, card_univ, even, nsmul_eq_mul,
    hits, Nat.cast_mul, Nat.cast_ofNat]
  ring

/--
id: F0146
from: [I0075, F0145]
keywords: [Boolean Fold, binomial tail, sign vector]

The matching subset determines the whole sign vector.
-/
theorem inject (x : I → Bool) : Function.Injective (hits x) := by
  intro s t h
  funext i
  have e : x i = s i ↔ x i = t i := by
    simpa [hits] using (show i ∈ hits x s ↔ i ∈ hits x t by rw [h])
  cases hs : s i <;> cases ht : t i <;> cases he : x i <;> simp_all

variable [DecidableEq I]

/--
id: F0147
from: [I0075, F0146]
keywords: [Boolean Fold, binomial tail, agreement count]

Count the sign patterns of large agreement using binomial layers.
-/
theorem count (x : I → Bool) (k : ℕ) :
    (univ.filter fun s => k ≤ (hits x s).card).card ≤ tail (Fintype.card I) k := by
  let A := univ.filter fun s => k ≤ (hits x s).card
  have maps : (A : Set (I → Bool)).MapsTo (fun s => (hits x s).card - k)
      (range (Fintype.card I + 1)) := by
    intro s _
    exact mem_range.mpr (Nat.lt_succ_of_le ((Nat.sub_le _ _).trans (card_le_univ _)))
  unfold tail
  rw [card_eq_sum_card_fiberwise maps]
  refine sum_le_sum fun i _ => ?_
  rw [← card_univ, ← card_powersetCard]
  refine card_le_card_of_injOn (hits x) ?_ (inject x).injOn
  intro s hs
  obtain ⟨a,b⟩ := mem_filter.mp hs
  have le := (mem_filter.mp a).2
  exact mem_powersetCard.mpr ⟨subset_univ _, by omega⟩

/--
id: F0148
from: [I0075, F0145, F0147]
keywords: [Boolean Fold, binomial tail, 512-value alphabet]

A rigorous tail for a single translated response in the 512-value
alphabet. For simplicity, equality at the lower endpoint is also counted.
-/
theorem outside (x : I → Bool) {m : ℕ} (even : Fintype.card I = 2*m)
    (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ¬(-256 ≤ (hits x s).card - (m:ℤ) ∧
      (hits x s).card - (m:ℤ) ≤ 255)) :
    bad.card ≤ 2 * tail (2*m) (m+256) := by
  let t := fun i => !(x i)
  let A := fun y : I → Bool => univ.filter fun s => m+256 ≤ (hits y s).card
  have sub : bad ⊆ A x ∪ A t := by
    intro s hs
    have total : (hits x s).card + (hits t s).card = 2*m := by
      have eq : hits t s = univ.filter fun i => ¬x i = s i := by
        ext i
        simp only [t, hits, mem_filter]
        cases x i <;> cases s i <;> simp
      rw [eq, hits, card_filter_add_card_filter_not, card_univ, even]
    have h := large s hs
    simp only [A, mem_union, mem_filter, mem_univ, true_and]
    omega
  refine (card_le_card sub).trans ((card_union_le _ _).trans ?_)
  rw [two_mul, ← even]
  exact Nat.add_le_add (count x _) (count t _)

/--
id: F0149
from: [I0075, F0144, F0148]
keywords: [Boolean Fold, binomial tail, union bound]

A per-output upper bound can be summed over positions and groups.
The cardinality limit counts outputs, not independent draws.
-/
theorem budget (x : I → Bool) {m : ℕ} (even : Fintype.card I = 2*m)
    (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ¬(-256 ≤ (hits x s).card - (m:ℤ) ∧
      (hits x s).card - (m:ℤ) ≤ 255))
    (hm : 256 ≤ m) (r total : ℕ)
    (cost : 2 * Nat.choose (2*m) (m+256) * (m+257) * total * r ≤ 2^(2*m) * 513) :
    bad.card * total * r ≤ Fintype.card (I → Bool) := by
  rw [Fintype.card_fun, Fintype.card_bool, even]
  have h := ratio (2*m) (m+256) (by omega) (by omega)
  rw [show 2*(m+256)+1-2*m = 513 by omega] at h
  apply Nat.le_of_mul_le_mul_right _ (by decide : 0 < 513)
  calc
    _ ≤ 2 * tail (2*m) (m+256) * total * r * 513 := by gcongr; exact outside x even bad large
    _ = 2 * (tail (2*m) (m+256) * 513) * total * r := by ring
    _ ≤ 2 * (Nat.choose (2*m) (m+256) * (m+256+1)) * total * r := by gcongr
    _ ≤ _ := by simpa only [Nat.mul_assoc] using cost

set_option maxHeartbeats 1500000 in
/--
id: F0150
from: [I0075, F0149]
keywords: [Boolean Fold, binomial tail, 128 blocks]

For 128 blocks of 31 taps, union over 15 × 2²⁰ outputs costs
at most 2⁻²⁷ in honest rejection probability.
-/
theorem small (x : I → Bool) (n : Fintype.card I = 3968)
    (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ¬(-256 ≤ ((hits x s).card:ℤ) - 1984 ∧
      ((hits x s).card:ℤ) - 1984 ≤ 255)) :
    bad.card * (15*2^20) * 2^27 ≤ Fintype.card (I → Bool) := by
  refine budget (m := 1984) x n bad (by simpa using large) (by decide) _ _ ?_
  rw [Nat.choose_eq_factorial_div_factorial (by decide), Nat.factorial_eq_factorialBinarySplitting]
  decide +kernel

set_option maxHeartbeats 2000000 in
/--
id: F0151
from: [I0075, F0149]
keywords: [Boolean Fold, binomial tail, 256 blocks]

For 256 blocks of 31 taps, the same three-digit alphabet costs
at most one in ten across 4 × 2²¹ outputs.
-/
theorem wide (x : I → Bool) (n : Fintype.card I = 7936)
    (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ¬(-256 ≤ ((hits x s).card:ℤ) - 3968 ∧
      ((hits x s).card:ℤ) - 3968 ≤ 255)) :
    bad.card * (4*2^21) * 10 ≤ Fintype.card (I → Bool) := by
  refine budget (m := 3968) x n bad (by simpa using large) (by decide) _ _ ?_
  rw [Nat.choose_eq_factorial_div_factorial (by decide), Nat.factorial_eq_factorialBinarySplitting]
  decide +kernel

end Akita.BitCount
