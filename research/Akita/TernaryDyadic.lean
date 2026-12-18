import Akita.TernaryLimit
import Mathlib.Data.Nat.Prime.Basic

/-! I0689. At a multiple of the register capacity the column rule
reduces to one product. Characterize the exact tie regime. -/
namespace Akita.TernaryDyadic
open Finset RatioPartials TriangleMask TrianglePrice TernaryLimit
variable {I : Type} [Fintype I]

/--
id: F4821
from: [I0689, F4820, E04868, E04872]
keywords: [integer multiple, ternary width, support count, signed endpoint]

At target t times the negative capacity, multiply the number of
live coefficients by t+1 and compare directly with this capacity.
-/
theorem multiple (w : I → ℤ) (Q M t : ℤ) (tern : ∀ i, -1 ≤ w i ∧ w i ≤ 1)
    (hq : 0 < Q) (hm : 0 < M) (ht : 0 < t) :
    safe (fun _ => 1) w (t*Q*M) Q M (M-1) ↔
      (t+1)*(support w).card < M ∨ ((t+1)*(support w).card=M ∧ ∃ i, w i < 0) := by
  have bk : band (t*Q*M) Q M (t+1) :=
    ⟨by omega,by simp,by linarith only [mul_pos hq hm]⟩
  have factor (d : ℤ) : excess (t*Q*M) Q M (t+1) d=Q*(t+2)*(M-(t+1)*d) := by
    unfold excess chord
    ring
  have pos : 0 < Q*(t+2) := by positivity
  rw [TernaryLimit.criterion _ _ _ _ _ tern (by positivity) hq hm bk,factor,
    mul_pos_iff_of_pos_left pos,mul_eq_zero,or_iff_right pos.ne',sub_pos,sub_eq_zero,eq_comm]

/--
id: F4822
from: [I0619, I0689, F4208, F4821, E04868, E04872]
keywords: [power of two, exact capacity, support at equality, Mersenne multiple]

A tie is possible in the product test exactly at the complementary
powers of two. Both the support size and multiplier are determined.
-/
theorem dyadic (d r : ℕ) (t : ℤ) (ht : 0 < t) :
    (t+1)*d=(2:ℤ)^r ↔
      ∃ s : ℕ, 0 < s ∧ s ≤ r ∧ t+1=(2:ℤ)^s ∧ d=2^(r-s) := by
  constructor
  · intro eq
    have cast : (t+1).toNat*d=(2:ℕ)^r := by
      zify
      rw [Int.toNat_of_nonneg (by omega)]
      exact eq
    obtain ⟨s,rs,pow⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp
      (show (t+1).toNat ∣ (2:ℕ)^r from ⟨d,cast.symm⟩)
    have co := congrArg (fun n : ℕ => (n:ℤ)) pow
    simp only [Int.toNat_of_nonneg (show 0 ≤ t+1 by omega),Nat.cast_pow,Nat.cast_ofNat] at co
    refine ⟨s,?_,rs,co,?_⟩
    · by_contra! bad
      rw [show s=0 by omega,pow_zero] at co
      omega
    · rw [pow] at cast
      apply mul_left_cancel₀ (show (2:ℕ)^s ≠ 0 by positivity)
      rw [cast,← pow_add,Nat.add_sub_of_le rs]
  · rintro ⟨s,_,rs,e,rfl⟩
    rw [e,Nat.cast_pow,Nat.cast_ofNat,← pow_add,Nat.add_sub_of_le rs]

/--
id: F4823
from: [I0689, F4821, F4822, E04867, E04868, E04872]
keywords: [even multiple, signed binary accumulator, exact count, no boundary]

At an even positive multiple, universal signed safety is completely
independent of the signs of the ternary coefficients.
-/
theorem even (w : I → ℤ) (Q t : ℤ) (r : ℕ) (tern : ∀ i, -1 ≤ w i ∧ w i ≤ 1)
    (hq : 0 < Q) (ht : 0 < t) (ev : Even t) :
    safe (fun _ => 1) w (t*Q*2^r) Q (2^r) (2^r-1) ↔
      (t+1)*(support w).card < 2^r := by
  rw [multiple _ _ _ _ tern hq (by positivity) ht]
  apply or_iff_left
  rintro ⟨eq,_⟩
  obtain ⟨s,sp,_,e,_⟩ := (dyadic _ _ _ ht).mp eq
  obtain ⟨y,ys⟩ := ev
  rw [show s=(s-1)+1 by omega,pow_succ] at e
  omega

end Akita.TernaryDyadic
