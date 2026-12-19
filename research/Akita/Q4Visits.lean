import Akita.Q4Play

/-! I0809. Apply (160) before replacing an address sum by
a budget. A stopped prover reports a separate null statement. -/
namespace Akita.Q4Visits
open Q4Folds Q4Ledger Finset Q4Guarded
open scoped Classical
noncomputable section
variable {A : Type} (fee : A → ℕ) (v : Q4System.Mode)

structure History (v : Q4System.Mode) (fee : A → ℕ) where
  asked : Finset A
  cheap : Finset A
  final : Finset A
  prior : cheap ⊆ asked
  rate : ∀ i ∈ asked, fee i≤232
  cut : ∀ i ∈ cheap, fee i≤1
  price : (∑ i ∈ final, fee i)≤completion v+2+cap
  stop : cheap.card<41 → (∑ i ∈ final, fee i)=0

variable {v fee} (h : History v fee)
def charge := ∑ i ∈ h.asked ∪ h.final, fee i

/--
id: F6606
from: [I0809, F6407, F6598, E05740]
keywords: [distinct visits, amortized cost, verifier completion, null statement]

Unused credit applies to verifier addresses on the very same run.
Short runs of the modified prover have a zero-price completion.
-/
theorem paid : (∑ i ∈ h.final, fee i)≤231*h.cheap.card := by
  by_cases a : h.cheap.card<41
  · rw [h.stop a]
    exact Nat.zero_le _
  exact h.price.trans ((total v).1.trans ((total v).2.1.trans
    (Nat.mul_le_mul_left _ (Nat.le_of_not_lt a))))

/--
id: F6607
from: [I0809, F6597, F6606]
keywords: [pathwise charge, extraction error, distinct oracle queries]

This uses only the actual prover visits and a bound on the
unguessed final packet. A full verifier visit paid for earlier
never needs a second debit.
-/
theorem actual : charge h≤232*h.asked.card := by
  have add : (∑ i ∈ h.asked, fee i)+231*h.cheap.card≤232*h.asked.card := by
    rw [← sum_sdiff h.prior (f:=fee),add_assoc]
    have a : (∑ i ∈ h.asked \ h.cheap, fee i)≤
        (h.asked \ h.cheap).card*232 := by
      simpa using sum_le_sum (s:=h.asked \ h.cheap)
        (fun i hi => h.rate i (mem_sdiff.mp hi).1)
    have b : (∑ i ∈ h.cheap, fee i)≤h.cheap.card := by
      simpa using sum_le_sum (s:=h.cheap) h.cut
    rw [card_sdiff_of_subset h.prior] at a
    have := card_le_card h.prior
    omega
  unfold charge
  refine (Nat.le_add_right _ (∑ i ∈ h.asked ∩ h.final, fee i)).trans ?_
  rw [sum_union_inter]
  exact (Nat.add_le_add (le_refl _) (paid h)).trans add

variable {Ω : Type} [Fintype Ω]
/--
id: F6608
from: [I0809, F6607]
keywords: [expected weight, adaptive count, no per-lane maximum]

Retain the sum of actual visits over tapes. Dividing by the
same sample count on both sides gives the expectation version.
-/
theorem aggregate (g : Ω → History v fee) :
    (∑ x, charge (g x))≤232*∑ x, (g x).asked.card := by
  rw [mul_sum]
  exact sum_le_sum fun _ _ => actual _

/--
id: F6609
from: [I0809, F6607, F6608, E05744]
keywords: [disjoint domains, adaptive interleaving, common budget, two projections]

The same outer prover histories are used for both projections.
The two completions may differ, independently of the budget.
-/
theorem halves {B : Type} {other : B → ℕ} (g : Ω → History v fee)
    (j : Ω → History v other) {q : ℕ}
    (cost : ∀ x, (g x).asked.card+(j x).asked.card≤q) :
    (∑ x, charge (g x))+(∑ x, charge (j x))≤2*(116*q*Fintype.card Ω) := by
  rw [← sum_add_distrib]
  have a : ∀ x, charge (g x)+charge (j x)≤232*q := by
    intro x
    exact (Nat.add_le_add (actual _) (actual _)).trans
      (by rw [← mul_add];exact Nat.mul_le_mul_left _ (cost x))
  refine (sum_le_sum (s:=univ) fun i _ => a i).trans ?_
  rw [sum_const,card_univ,smul_eq_mul]
  exact le_of_eq (by ring)

end
end Akita.Q4Visits
