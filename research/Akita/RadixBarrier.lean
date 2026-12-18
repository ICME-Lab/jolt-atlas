import Akita.RadixPrice
import Akita.StripGrid

/-! I0700. A representative that makes positional digits
expensive in every order. All counts concern the span test. -/
namespace Akita.RadixBarrier
open RadixPrice StripBits

abbrev b : ℤ := 8194
abbrev v : ℤ := 2731
abbrev a : ℤ := 6227440000003

def fine (i : ℕ) : ℤ := -8*(i%2:ℕ)-(if 2 ≤ i then 12 else 0)
def bonus (i : ℕ) : ℤ := if i=1 then 4 else if i%2=1 then 16 else 0

/--
id: F5015
from: [I0700, F5013, F5014, E04964, E04966]
keywords: [integer tangent, octal digit, singleton rebate, mixed radix]

The tangent through the three- and four-bit lengths can charge
all singleton digits at their actual unit cost.
-/
theorem tangent (j : ℕ) :
    8*(j:ℤ)-7-10*(if j=1 then 0 else 1) ≤ 2^j-1 := by
  by_cases h : j<4
  · interval_cases j <;> decide
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le (show 4≤j by omega)
  clear h
  induction k with
  | zero => decide
  | succ k ih =>
    rw [if_neg (by omega : 4+k.succ ≠ 1),Nat.add_succ,pow_succ]
    rw [if_neg (by omega : 4+k ≠ 1)] at ih
    omega

/--
id: F5016
from: [I0700, F5013, F5014, F5015, E04964, E04966]
keywords: [positional digits, worst inverse, first word, three returns]

Even five active digits with at most three wider than a bit
cannot cover the fourteen residue bits at the 48-bit budget.
The final stride has not been charged yet.
-/
theorem first (xs : List ℕ) (width : xs.sum=14) (count : xs.length≤5)
    (groups : wide xs≤3) : 16*b < 16385+price b v 0 xs := by
  have step (i j : ℕ) :
      (8*b)*j+(-7*b)+(-10*b)*(if j=1 then 0 else 1)+
        (-(2:ℤ)^(i+j))-(-(2:ℤ)^i) ≤ 3*cost b v i j := by
    linarith only [third b v (by decide) (by decide) i j,
      mul_le_mul_of_nonneg_left (tangent j) (by decide : 0≤b)]
  have bound := telescope b v 3 (8*b) (-7*b) (-10*b)
    (fun k => -(2:ℤ)^k) step 0 xs
  rw [width] at bound
  norm_num [b] at bound ⊢
  omega

/--
id: F5017
from: [I0700, F5014, E04965, E04966]
keywords: [odd exponent, extra separation, parity correction, one third]

The exact one-bit costs at odd positions improve the coarse
one-third bound. For large positions the claimed bound is negative.
-/
theorem oddStep (i : ℕ) : b-(2:ℤ)^i+bonus i ≤ 3*|step b v i| := by
  by_cases h : i<14
  · interval_cases i <;> decide
  have large : (2:ℤ)^14≤2^i := pow_le_pow_right₀ (by decide) (show 14 ≤ i by omega)
  have nn := abs_nonneg (step b v i)
  have u : bonus i≤16 := by unfold bonus; split_ifs <;> decide
  norm_num [b] at large ⊢
  unfold b v at nn
  omega

/--
id: F5018
from: [I0700, F5013, F5014, F5017, E04965, E04966]
keywords: [local potential, small blocks, second tangent, parity bonus]

A parity potential allocates the extra slack to short digits.
The first odd position loses twelve units exactly once.
-/
theorem localPrice (i j : ℕ) :
    (2*b-8)*(j:ℤ)+(16-b)+0*(if j=1 then 0 else 1)+
      (fine (i+j)-2^(i+j))-(fine i-2^i) ≤ 3*cost b v i j := by
  by_cases one : j=1
  · subst j
    have t : 8+fine (i+1)-fine i≤bonus i := by
      unfold fine bonus
      split_ifs <;> omega
    rw [cost,pow_one,show (2:ℤ)-1=1 by decide,one_mul,pow_succ,Nat.cast_one,zero_mul]
    linarith only [t,oddStep i]
  have base := third b v (by decide) (by decide) i j
  have tan : 2*(j:ℤ)-1 ≤ 2^j-1 := by
    clear base one
    induction j with
    | zero => decide
    | succ j ih =>
      rw [pow_succ]
      by_cases low : j=0
      · subst j
        decide
      omega
  have extra : 8*(2-(j:ℤ))+fine (i+j)-fine i ≤ 0 ∨ j=0 := by
    unfold fine
    split_ifs <;> omega
  rcases extra with e|rfl
  · linarith only [base,e,mul_le_mul_of_nonneg_left tan (by decide : 0≤b)]
  · simp only [cost,Nat.cast_zero,Nat.add_zero,pow_zero,sub_self,zero_mul,mul_zero]
    unfold b
    omega

/--
id: F5019
from: [I0700, F5013, F5018, E04965, E04966]
keywords: [positional digits, parity obstruction, seven returns, exact last stride]

At the 47-bit budget any nine active digits fail. Here the
actual final stride contributes the decisive last term.
-/
theorem second (xs : List ℕ) (width : xs.sum=14) (count : xs.length≤9) :
    8*b < 16385+price b v 0 xs+|mid b (v*StripGrid.jump 14 a b)| := by
  have bound := telescope b v 3 (2*b-8) (16-b) 0 (fun k => fine k-2^k) localPrice 0 xs
  rw [width] at bound
  rw [show |mid b (v*StripGrid.jump 14 a b)|=2729 by decide]
  norm_num [fine,b] at bound ⊢
  omega

end Akita.RadixBarrier
