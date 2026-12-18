import Akita.ScoreCone

/-! I0710. One recurrence for the lower bound and the explicit code.
Signed letters −1,0,1 are represented by 0,1,2. -/
namespace Akita.SignedCount
open Finset

def ways : ℕ → ℤ → ℕ
  | 0,j => if j=0 then 1 else 0
  | n+1,j => ways n (j+1)+ways n j+ways n (j-1)

abbrev Word (n : ℕ) := Fin n → Fin 3
def balance {n : ℕ} (w : Word n) := (∑ i, ((w i).val:ℤ))-n
abbrev Code (n : ℕ) := {w : Word n // balance w=0}

/--
id: F5225
from: [I0710, E05052, E05055]
keywords: [central trinomial coefficient, signed words, shifted recurrence, exact count]

For every signed offset the recurrence counts precisely its ternary words.
-/
theorem words (n : ℕ) (j : ℤ) :
    (∑ w : Word n, if balance w=j then (1:ℕ) else 0)=ways n j := by
  induction n generalizing j with
  | zero => simp [balance,ways,eq_comm]
  | succ n ih =>
    let e : Fin 3 × Word n ≃ Word (n+1) := Fin.consEquiv (fun _ => Fin 3)
    have split (b : Fin 3) (w : Word n) :
        balance (e (b,w))=j ↔ balance w=j+1-b.val := by
      unfold balance
      rw [Fin.sum_univ_succ]
      simp only [e,Fin.consEquiv,Equiv.coe_fn_mk,Fin.cons_zero,Fin.cons_succ]
      omega
    rw [← Equiv.sum_comp e,Fintype.sum_prod_type]
    simp only [split,ih,Fin.sum_univ_three]
    rw [ways]
    norm_num
    all_goals ring_nf

/--
id: F5226
from: [I0710, F5225, E05052]
keywords: [balanced ternary, exact population, signed alphabet]

The balanced code has central trinomial size.
-/
theorem population (n : ℕ) : Fintype.card (Code n)=ways n 0 := by
  rw [← words,← sum_filter]
  simp [Code,Fintype.card_subtype]

/--
id: F5227
from: [I0710, E05055]
keywords: [nonempty level, degree budget, shifted trinomial]

A pair of feasible degree budgets always has at least one word.
-/
theorem pos (n : ℕ) (j : ℤ) (lo : -(n:ℤ)≤j) (hi : j≤n) : 0<ways n j := by
  induction n generalizing j with
  | zero => simp [ways,show j=0 by omega]
  | succ n ih =>
    rw [ways]
    rcases lt_trichotomy j 0 with h|h|h
    · have := ih (j+1) (by omega) (by omega)
      omega
    · have := ih j (by omega) (by omega)
      omega
    · have := ih (j-1) (by omega) (by omega)
      omega

/--
id: F5228
from: [I0710, E05052, E05055]
keywords: [monotone capacity, padding, ternary words]

An extra unused slot preserves every offset.
-/
theorem mono (j : ℤ) : Monotone (fun n => ways n j) := by
  apply monotone_nat_of_le_succ
  intro n
  change ways n j≤ways (n+1) j
  simp only [ways]
  omega

set_option maxRecDepth 4096 in
/--
id: F5229
from: [I0706, I0710, F5226, E05052, E05055]
keywords: [ten slots, eleven slots, population threshold, normalization group]

These are the two central coefficients at the group threshold.
-/
theorem levels : ways 10 0=8953 ∧ ways 11 0=25653 := by decide +kernel

end Akita.SignedCount
