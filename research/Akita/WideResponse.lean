import Akita.OpeningBasis
import Akita.PackedResponse

/-! The opening radix changes the producer's range contract and the
number of digit blocks. The incoming octal alphabet stays fixed. -/
namespace Akita.WideResponse
open Finset PackedResponse

def fits (m r : ℤ) : Prop :=
  ∀ x y : ℤ, (-m ≤ x ∧ x < m) → (-m ≤ y ∧ y < m) → |x-y| ≤ r

/--
id: F0450
from: [I0121, I0122]
keywords: [wide response, packed accumulation, digit diameter]

The exact maximum difference of two centered digits is attained at opposite endpoints.
-/
theorem diameter (m r : ℤ) (hm : 0 < m) : fits m r ↔ 2*m-1 ≤ r := by
  constructor
  · intro h
    have k := h (m-1) (-m) (by omega) (by omega)
    rw [abs_le] at k
    omega
  · intro hr x y hx hy
    rw [abs_le]
    omega

/--
id: F0451
from: [I0121, F0450]
keywords: [wide response, packed accumulation, octal limit]

Among the four candidate alphabets only octal fits the original outer difference bound.
-/
theorem fixedLimit (b : ℕ) (l : 3 ≤ b) (h : b ≤ 6) :
    fits ((2:ℤ)^(b-1)) 7 ↔ b = 3 := by
  rw [diameter _ _ (by positivity)]
  interval_cases b <;> decide

/--
id: F0452
from: [I0122, F0387]
keywords: [wide response, packed accumulation, 192 blocks]

A partial sum of at most 192 blocks is short when each block has absolute mass 31.
-/
theorem wider {B : Type*} (s : Finset B) (x : B → ℤ) (size : s.card ≤ 192)
    (hx : ∀ i ∈ s, |x i| ≤ 31*4) :
    |∑ i ∈ s, x i| ≤ 23808 := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum hx).trans ?_)
  rw [sum_const, nsmul_eq_mul]
  omega

/--
id: F0453
from: [I0122, F0390, F0452]
keywords: [wide response, packed accumulation, decoding bias]

The expanded bound permits exact recovery and the decoding bias fits signed 32 bits.
-/
theorem recover (x y : ℤ) (hx : |x| ≤ 23808) (hy : |y| ≤ 23808) :
    |join x y| ≤ 1560304896 ∧ |join x y + 32768| < 2147483648 ∧
    first (join x y) = x ∧ second (join x y) = y := by
  unfold first second join
  rw [abs_le] at hx hy
  rw [abs_le, abs_lt]
  omega

/--
id: F0454
from: [I0122, F0452, F0453]
keywords: [wide response, packed accumulation, paired result]

Packed accumulation of the widened batch returns the two intended signed sums.
-/
theorem response {B : Type*} (T : Finset B) (cap : T.card ≤ 192)
    (x y : B → ℤ) (hx : ∀ b ∈ T, |x b| ≤ 31*4)
    (hy : ∀ b ∈ T, |y b| ≤ 31*4) :
    let z := ∑ b ∈ T, join (x b) (y b)
    |z| ≤ 1560304896 ∧ |z + 32768| < 2147483648 ∧
    first z = ∑ b ∈ T, x b ∧ second z = ∑ b ∈ T, y b := by
  have h := recover _ _ (wider T x cap hx) (wider T y cap hy)
  simpa only [join, sum_add_distrib, ← mul_sum] using h

/--
id: F0455
from: [I0122, F0388, F0454]
keywords: [wide response, packed accumulation, mass requirement]

The old cap is insufficient and the worst-case mass of the shorter subring would break recovery.
-/
theorem requiresUnits :
    (23744:ℤ) < 6*32*31*4 ∧ (32767:ℤ) < 6*32*(31+2*11)*4 ∧
    first (join (6*32*(31+2*11)*4) 0) ≠ 6*32*(31+2*11)*4 := by decide

def layout (h p blocks : ℕ) : Prop :=
  (h=2 ∧ p=2048 ∧ blocks=32) ∨ (h=8 ∧ p=512 ∧ blocks=32) ∨
  (h=4 ∧ p=2048 ∧ blocks=16) ∨ (h=8 ∧ p=1024 ∧ blocks=16)

/--
id: F0456
from: [I0122, F0389]
keywords: [wide response, packed accumulation, slab extent]

All new digit layouts preserve the extent of the input slab and halve or retain the output size.
-/
theorem extents (h p blocks : ℕ) (ok : layout h p blocks) :
    blocks*128*h*p = 2^24 ∧ 6*blocks ≤ 192 ∧
    ((blocks=16 ∧ h*p=8192 ∧ 128*h*p=2^20 ∧ blocks*128=2048) ∨
     (blocks=32 ∧ h*p=4096 ∧ 128*h*p=2^19 ∧ blocks*128=4096)) := by
  rcases ok with ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ <;> decide

/--
id: F0457
from: [I0122, F0392, F0456]
keywords: [wide response, packed accumulation, adjacent lanes]

Adjacent lanes move together for each retained and new 128-coefficient geometry.
-/
theorem adjacent (h p blocks i k j : ℕ) (ok : layout h p blocks)
    (hk : 2*k < h) (hi : i<128) (hj : j<128) :
    2*k+1 < h ∧ (h*i+2*k < h*j ↔ h*i+2*k+1 < h*j) ∧
    (h*i+2*k+1+h*128-h*j)%(h*128) = (h*i+2*k+h*128-h*j)%(h*128)+1 := by
  rcases ok with ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩ <;> omega

end Akita.WideResponse
