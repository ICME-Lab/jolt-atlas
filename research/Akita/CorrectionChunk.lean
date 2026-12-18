import Akita.MirrorPrice
import Akita.SplitDigits

/-! I0773. Pay for one diagonal mirror per dyadic group.
Mark exactly one pivot in the physical correction layout. -/
namespace Akita.CorrectionChunk
open Finset SplitDigits
variable {I F : Type*} [DecidableEq I]

/--
id: F5779
from: [I0773, F5736, F5774, F5777, E05472]
keywords: [odd correction, distinguished chunk, diagonal reuse, pivot]

A repeated diagonal read has one coefficient for the chunk.
Membership of the pivot is a fact about the physical layout.
-/
theorem mirror [CommRing F] (s : Finset I) (p : I) (x : F) :
    (∑ i ∈ s, ((2:F) - if i=p then 1 else 0) * x) =
      (2*(s.card:F)-(if p∈s then 1 else 0)) * x := by
  rw [← sum_mul,sum_sub_distrib]
  simp [nsmul_eq_mul,mul_comm]

/--
id: F5780
from: [I0773, F5736, F5779]
keywords: [one pivot, repeated address, field weight, correction total]

A list of length h+1 recovers the missing odd mass with one
exceptional unit. Any partition may put it in a designated chunk.
-/
theorem mass (s : Finset I) (p : I) (h : ℕ) (size : s.card=h+1) (member : p∈s) :
    (∑ i ∈ s, ((2:ℤ) - if i=p then 1 else 0)) = 2*(h:ℤ)+1 := by
  have a := mirror s p (1:ℤ)
  simp only [mul_one, if_pos member,size,Nat.cast_add,Nat.cast_one] at a
  rw [a]
  ring

/--
id: F5781
from: [I0773, F5710, F5757, E05474]
keywords: [binary weight, unit refund, population count, truncated width]

The unit bit is the only possible shortfall at price two,
even if only the low digits are counted.
-/
theorem refund (k x : ℕ) : 2*ones k x ≤ x+1 := by
  have weak (d y : ℕ) : ones d y ≤ y := by
    induction d generalizing y with
    | zero => simp [ones]
    | succ d ih =>
      rw [ones]
      have p := ih (y/2)
      omega
  cases k with
  | zero => simp [ones]
  | succ k =>
    rw [ones]
    have p := weak k (x/2)
    omega

omit [DecidableEq I] in
/--
id: F5782
from: [I0773, F5781, E05471, E05474]
keywords: [mirror reads, logical crossover, mean deficit, address dictionary]

For complete-width chunk counts and one row per axis entry,
a mean deficit below two suffices. The same inequality holds
for truncated counts. The common price excludes all padding.
-/
theorem cheaper (s : Finset I) (k base : ℕ) (h : I → ℕ)
    (short : (∑ i ∈ s, h i)<2*s.card) :
    base + 2*s.card + (∑ i ∈ s, ones k (h i+1)) < base + 4*s.card := by
  have eq := sum_le_sum (s:=s) fun i _ => refund k (h i+1)
  rw [← mul_sum,sum_add_distrib,sum_add_distrib] at eq
  simp only [sum_const,smul_eq_mul,mul_one] at eq
  omega

end Akita.CorrectionChunk
