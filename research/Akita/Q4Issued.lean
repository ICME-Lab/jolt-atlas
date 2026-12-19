import Akita.Q4Bundle

/-! I0815. Compute the expected number of streams forwarded
at one nonce. The extractor's per-coordinate price is unchanged. -/
namespace Akita.Q4Issued
open Q4Guarded Q4Bundle Q4Tape Finset
open scoped Classical
noncomputable section

variable {Ω A : Type} [Fintype Ω] [Fintype A] (d : Draw Ω A)
  (p : Ω → Prop) (r : A → ℕ)

/--
id: F6784
from: [I0815, F5891, F6783]
keywords: [exchange, fixed attempt, exact expected fee, finite table]

Any fee on a word can be summed separately from an
independent visit predicate using the one-block involution.
-/
theorem split (h : Fixed d p) :
    (∑ x, if p x then r (d.get x) else 0)*Fintype.card A=
      (∑ x, if p x then 1 else 0)*(∑ i, r i) := by
  let f (v : Ω × A) := if p v.1 then r (d.get v.1) else 0
  have s := ((Q4Tape.flip d).sum_comp f).symm
  unfold Fixed at h
  simp only [Fintype.sum_prod_type,f,Q4Tape.flip,Equiv.coe_fn_mk,h,d.read] at s
  rw [sum_mul,sum_mul]
  refine Eq.trans ?_ (s.trans ?_)
  · refine sum_congr rfl fun i _ => ?_
    rw [sum_const,card_univ,smul_eq_mul,mul_comm]
  apply sum_congr rfl
  intro x _
  by_cases a : p x <;> simp [a]

def units (i : Level) (u : Work) :=
  if u ∈ pass (bits i) then width i else 0

/--
id: F6785
from: [I0815, F6411, F6781]
keywords: [joint fold attempt, independent word, 13 over 8, aggregate fee]

The full vector may be requested even if only its
guard was read. This ceiling applies before seeing the word.
-/
theorem charge (i : Level) :
    8*(∑ u, units i u)≤13*Fintype.card Work := by
  have h := mask (Q4Bundle.sizes.2 i).1
  unfold Suffix.bound at h
  have b := h.trans_eq (Nat.one_mul _)
  have m : (∑ u, units i u)=(pass (bits i)).card*width i := by
    unfold units
    rw [← sum_filter,filter_mem_eq_inter,univ_inter,sum_const,smul_eq_mul]
  rw [m,mul_left_comm]
  calc
    _ ≤ (pass (bits i)).card*(13*2^bits i) :=
      Nat.mul_le_mul_left _ (Q4Bundle.sizes.2 i).2.2
    _ ≤ _ := by rw [mul_left_comm];exact Nat.mul_le_mul_left _ b

/--
id: F6786
from: [I0815, F6783, F6784, F6785]
keywords: [visited key, random attempts, independent mask, total indexed streams]

The expected debit is proportional to the expected number
of *visits*. No conditioning on the final number of attempts.
-/
theorem visited (i : Level) (g : Draw Ω Work) (h : Fixed g p) :
    8*(∑ x, if p x then units i (g.get x) else 0)≤
      13*(∑ x, if p x then 1 else 0) := by
  apply Nat.le_of_mul_le_mul_right _ (show 0<Fintype.card Work from Fintype.card_pos)
  rw [mul_assoc,split g p _ h,mul_left_comm,mul_assoc 13,mul_left_comm 13]
  exact Nat.mul_le_mul_left _ (charge i)

end
end Akita.Q4Issued
