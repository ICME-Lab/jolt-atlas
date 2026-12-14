import Akita.RoundTie
import Mathlib.Tactic.IntervalCases

/-! Detect malformed octal words. Only the uniform range error requires
an equality-weighted selector. All narrow positions share one integer sum. -/

namespace Akita.Octal
open RoundTie Finset

variable {F : Type*} [Field F]

def test (x : F) :=
  let s := x*(x+1)
  s*(s-2)*(s-6)*(s-12)

/--
id: F0166
from: [I0069, I0079, F0103, F0109]
keywords: [octal range check, boundary cells, degree eight]

The same degree-eight relation suffices for all ten cells.
-/
theorem roots (x : F) : test x = 0 ↔ ∃ z : ℤ, box z ∧ x = (z : F) := by
  have e : test x = (x-(-4))*(x-(-3))*(x-(-2))*(x-(-1))*(x-0)*(x-1)*(x-2)*(x-3) := by
    unfold test
    ring
  rw [e]
  simp only [mul_eq_zero, sub_eq_zero]
  constructor
  · rintro (((((((h|h)|h)|h)|h)|h)|h)|h)
    · exact ⟨-4,by unfold box; decide,by simpa using h⟩
    · exact ⟨-3,by unfold box; decide,by simpa using h⟩
    · exact ⟨-2,by unfold box; decide,by simpa using h⟩
    · exact ⟨-1,by unfold box; decide,by simpa using h⟩
    · exact ⟨0,by unfold box; decide,by simpa using h⟩
    · exact ⟨1,by unfold box; decide,by simpa using h⟩
    · exact ⟨2,by unfold box; decide,by simpa using h⟩
    · exact ⟨3,by unfold box; decide,by simpa using h⟩
  · rintro ⟨z,⟨l,h⟩,rfl⟩
    interval_cases z <;> norm_num

inductive Kind | full | binary | padding

def penalty (k : Kind) (x : ℤ) : ℤ :=
  match k with
  | .full => 0
  | .binary => x*(x+1)
  | .padding => x^2

def legal (k : Kind) (x : ℤ) : Prop :=
  match k with
  | .full => box x
  | .binary => -1 ≤ x ∧ x ≤ 0
  | .padding => x = 0

/--
id: F0167
from: [I0079, F0135, F0166]
keywords: [octal range check, boundary cells, nonnegative penalty]

On legal octal cells every extra restriction has a bounded
nonnegative integer defect, including the signed bit.
-/
theorem cost (k : Kind) (x : ℤ) (h : box x) :
    (0 ≤ penalty k x ∧ penalty k x ≤ 16) ∧ (penalty k x = 0 ↔ legal k x) := by
  obtain ⟨l,u⟩ := h
  cases k <;> interval_cases x <;> norm_num [penalty,legal,box]

/--
id: F0168
from: [I0079, F0058, F0135, F0167]
keywords: [octal range check, boundary cells, aggregate check]

The extra sum is exact at the public size even against arbitrary
malicious choices of the octal cells.
-/
theorem single {I : Type*} (s : Finset I) (n : s.card ≤ 2^24)
    (k : I → Kind) (x : I → ℤ) (h : ∀ i ∈ s, box (x i)) :
    ∑ i ∈ s, (penalty (k i) (x i) : ZMod P) = 0 ↔ ∀ i ∈ s, legal (k i) (x i) := by
  let q (i : I) := penalty (k i) (x i)
  have each (i) (hi : i ∈ s) := cost (k i) (x i) (h i hi)
  have pos : ∀ i ∈ s, 0 ≤ q i := fun i hi => (each i hi).1.1
  have cap : |∑ i ∈ s, q i| ≤ 268435456 := by
    rw [abs_of_nonneg (sum_nonneg pos)]
    calc
      _ ≤ ∑ _ ∈ s, (16:ℤ) := sum_le_sum fun i hi => (each i hi).1.2
      _ = (s.card:ℤ)*16 := by simp
      _ ≤ _ := by omega
  rw [← Int.cast_sum]
  constructor
  · intro eq i hi
    have zero : ∑ i ∈ s, q i = 0 :=
      Parity.no_wrap (p := P) cap (by norm_num) (by decide) (by simpa only [Int.cast_zero] using eq)
    exact (each i hi).2.mp ((sum_eq_zero_iff_of_nonneg pos).mp zero i hi)
  · intro good
    have all : ∑ i ∈ s, penalty (k i) (x i) = 0 :=
      sum_eq_zero fun i hi => (each i hi).2.mpr (good i hi)
    rw [all, Int.cast_zero]

/--
id: F0169
from: [I0079, F0164, F0168]
keywords: [octal range check, boundary cells, missing binary constraint]

Without the binary restriction, an octal change of two in the
boundary plane can cancel a change in the quotient.
-/
theorem missing_bit :
    ∃ u v : Word, valid u ∧ box v.bit ∧ v.lo.valid ∧ v.mid.valid ∧ v.hi.valid ∧
      total u = total v ∧ upper u ≠ upper v ∧ ¬valid v := by
  let z : Triple := ⟨0,0,0⟩
  exact ⟨⟨z,-1,z,z⟩,⟨z,1,⟨-1,0,0⟩,z⟩,by
    simp only [valid,box,Triple.valid,total,upper,lower,Triple.value,z]
    norm_num⟩

/--
id: F0170
from: [I0079, F0164, F0168]
keywords: [octal range check, boundary cells, missing octal constraint]

Without the octal restriction, an oversized low cell can also
cancel a unit change of the output while passing the narrow sum.
-/
theorem missing_range :
    ∃ u v : Word, valid u ∧ legal .binary v.bit ∧ total u = total v ∧
      upper u ≠ upper v ∧ ¬valid v := by
  let z : Triple := ⟨0,0,0⟩
  exact ⟨⟨z,0,z,z⟩,⟨⟨0,0,16⟩,0,⟨-1,0,0⟩,z⟩,by
    simp only [valid,legal,box,Triple.valid,total,upper,lower,Triple.value,z]
    norm_num⟩

end Akita.Octal
