import Akita.RadixUpper

/-! I0701. Center the signed step of each mixed-radix digit.
Only the active prefix of digits contributes to the displacement. -/
namespace Akita.RadixFold
open StripStep StripBits RadixPrice
open SharedDivisor (low)

def move (b v : ℤ) (i : ℕ) : List ℕ → ℤ → ℤ
  | [],_ => 0
  | j::xs,r => step b v i*(r%2^j)+move b v (i+j) xs (r/2^j)

def floor (b v : ℤ) (i : ℕ) : List ℕ → ℤ
  | [] => 0
  | j::xs => min (step b v i) 0*(2^j-1)+floor b v (i+j) xs

/--
id: F5033
from: [I0697, I0700, I0701, F4937, F4941, F5011, E04971]
keywords: [mixed radix, displacement interval, least signed step, integer quotient]

The signed displacement stays in the interval priced by the
digits. No bound on the word itself is needed for this direction.
-/
theorem band (b v : ℤ) (i : ℕ) (xs : List ℕ) (x : ℤ) :
    floor b v i xs≤move b v i xs x ∧
    move b v i xs x≤floor b v i xs+price b v i xs := by
  induction xs generalizing i x with
  | nil => simp [floor,move,price]
  | cons j xs ih =>
    have hw : (0:ℤ)<2^j := by positivity
    have r := Int.emod_nonneg x hw.ne'
    have s := Int.emod_lt_of_pos x hw
    have u : x%2^j≤2^j-1 := by omega
    obtain ⟨l,h⟩ := ih (i+j) (x/2^j)
    rw [floor,move,price,cost]
    rcases le_total 0 (step b v i) with z|z
    · rw [min_eq_right z,abs_of_nonneg z]
      exact ⟨by linarith only [l,mul_nonneg z r],
        by linarith only [h,mul_le_mul_of_nonneg_left u z]⟩
    · rw [min_eq_left z,abs_of_nonpos z]
      exact ⟨by linarith only [l,mul_le_mul_of_nonpos_left u z],
        by linarith only [h,mul_nonpos_of_nonpos_of_nonneg z r]⟩

/--
id: F5034
from: [I0545, I0697, I0701, F3669, F4937, F4941, E04971, E04972]
keywords: [displacement congruence, digit decomposition, mixed radix, exact source]

A complete active digit sequence has the required displacement
modulo b, starting at any public binary position.
-/
theorem law (b v : ℤ) (i : ℕ) (xs : List ℕ) (x : ℤ) (hb : 0<b)
    (hx : low (2^xs.sum) x) : along b v (2^i*x) (move b v i xs x) := by
  induction xs generalizing i x with
  | nil =>
    have z : x=0 := by simp only [List.sum_nil,pow_zero,low] at hx; omega
    simp [along,z,move]
  | cons j xs ih =>
    have hw : (0:ℤ)<2^j := by positivity
    rw [List.sum_cons,pow_add] at hx
    have hi : low (2^xs.sum) (x/2^j) :=
      ⟨Int.ediv_nonneg hx.1 hw.le,(Int.ediv_lt_iff_lt_mul hw).mpr
        (by rw [mul_comm]; exact hx.2)⟩
    obtain ⟨u,hu⟩ := (centered b v (2^i) hb).1
    obtain ⟨t,ht⟩ := ih (i+j) (x/2^j) hi
    refine ⟨u*(x%2^j)+t,?_⟩
    rw [move,step]
    rw [pow_add] at ht
    linear_combination (x%2^j)*hu + ht + v*2^i*(Int.emod_add_mul_ediv x ((2:ℤ)^j))

/--
id: F5035
from: [I0545, I0697, I0701, F3669, F4947, E04971, E04972]
keywords: [concatenation, active prefix, prefix quotient, digit displacement]

The suffix starts at the total bit length of the prefix.
This statement also holds above the active range.
-/
theorem append (b v : ℤ) (i : ℕ) (xs ys : List ℕ) (x : ℤ) :
    move b v i (xs++ys) x=move b v i xs x+
      move b v (i+xs.sum) ys (x/2^xs.sum) := by
  induction xs generalizing i x with
  | nil => simp [move]
  | cons j xs ih =>
    rw [List.cons_append,move,move,ih,List.sum_cons,Int.add_assoc,Nat.add_assoc,pow_add,
      Int.ediv_ediv_of_nonneg (by positivity : (0:ℤ)≤2^j)]

/--
id: F5036
from: [I0545, I0697, I0701, F3669, F4947, F4998, E04972]
keywords: [prefix independence, compensation bits, digit function, unused suffix]

Only the bits assigned to the residue affect its displacement.
Adding any multiple of the active range preserves this value.
-/
theorem periodic (b v : ℤ) (i : ℕ) (xs : List ℕ) (x k : ℤ) :
    move b v i xs (x+2^xs.sum*k)=move b v i xs x := by
  induction xs generalizing i x with
  | nil => rfl
  | cons j xs ih =>
    rw [List.sum_cons,pow_add,mul_assoc,move,move,Int.add_mul_emod_self_left,
      Int.add_mul_ediv_left _ _ (by positivity : (2:ℤ)^j≠0),ih]

end Akita.RadixFold
