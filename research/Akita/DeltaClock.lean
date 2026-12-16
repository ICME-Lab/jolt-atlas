import Akita.DeltaBand
import Akita.DeltaEnergy

/-! I0399. An integer window with a logarithmic clock.
The exponent can be large. Only relative powers enter integer reads. -/
namespace Akita.DeltaClock
open Finset

def edge (n : ℕ → ℕ) (W l t : ℕ) :=
  l ≤ t ∧ n t ≤ n l + W ∧ (l = 0 ∨ n (l-1) + W < n t)

/--
id: F2682
from: [I0399, F2678, E02786]
keywords: [moving endpoint, nondecreasing clock, earliest surviving write]

An endpoint exists even for repeated or skipped exponents. -/
theorem existsEdge (n : ℕ → ℕ) (W t : ℕ) : ∃ l, edge n W l t := by
  have h : ∃ i, n t ≤ n i + W := ⟨t,by omega⟩
  refine ⟨Nat.find h,Nat.find_min' h (m := t) (by omega),Nat.find_spec h,?_⟩
  by_cases hz : Nat.find h = 0
  · exact Or.inl hz
  exact Or.inr (lt_of_not_ge (Nat.find_min h (m := Nat.find h-1) (by omega)))

/--
id: F2683
from: [I0399, F2682, E02786]
keywords: [age threshold, endpoint validation, predecessor, monotone clock]

Two neighboring exponents determine all membership decisions. -/
theorem included (n : ℕ → ℕ) (hn : Monotone n) (W l t : ℕ) (ok : edge n W l t) (i : ℕ) :
    l ≤ i ↔ n t ≤ n i + W := by
  refine ⟨fun h => ok.2.1.trans (Nat.add_le_add_right (hn h) _),fun h => ?_⟩
  by_contra bad
  have := hn (show i ≤ l-1 by omega)
  rcases ok.2.2 with e | e <;> omega

/--
id: F2684
from: [I0399, F2679, F2683, E02786]
keywords: [dyadic age, exact numerator, relative power, separable coefficient]

A live numerator splits into write and read factors in any field
where two is nonzero. The ordinary exponent on the left is bounded. -/
theorem factor {R : Type*} [Field R] (two : (2:R) ≠ 0) (W x y : ℕ) (s : R)
    (lo : x ≤ y) (hi : y ≤ x+W) :
    W + x - y ≤ W ∧ (2:R)^(W+x-y)*s = (2^x*s)*(2^W/2^y) := by
  refine ⟨by omega,?_⟩
  rw [← mul_div_assoc,eq_div_iff (pow_ne_zero y two),mul_right_comm,← pow_add,
    Nat.sub_add_cancel (show y ≤ W+x by omega),pow_add]
  ring

/--
id: F2685
from: [I0399, F2683, E02787, E02789]
keywords: [exponential forgetting, stale prefix, attenuation, clock mantissa]

The last expired prefix has relative weight at most two to
the negative window width, including both mantissa endpoints. -/
theorem stale (x y W : ℕ) (s r : ℝ) (hr : 0 < r) (upper : s ≤ 2*r)
    (old : x+W < y) : 2^x*s/(2^y*r) ≤ 1/(2:ℝ)^W := by
  rw [div_le_div_iff₀ (by positivity) (by positivity),one_mul]
  calc
    _ ≤ (2:ℝ)^x*(2*r)*2^W := by gcongr
    _ = 2^(x+W+1)*r := by rw [pow_succ,pow_add]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) old) hr.le

/--
id: F2686
from: [I0399, F2683, F2684, F2685, E02787]
keywords: [integer window, prefix difference, scaled accumulator, Gated DeltaNet]

Multiplication by the current clock power converts the actual
bounded integer sum to a difference of two mathematical prefixes. -/
theorem difference {R : Type*} [CommRing R] (n : ℕ → ℕ) (hn : Monotone n)
    (s v : ℕ → R) (W l t : ℕ) (ok : edge n W l t) :
    (2:R)^(n t) * ∑ i ∈ Ico l t, 2^(W+n i-n t)*s i*v i =
      2^W*((∑ i ∈ range t, 2^(n i)*s i*v i) - (∑ i ∈ range l, 2^(n i)*s i*v i)) := by
  rw [← sum_range_add_sum_Ico (fun i => (2:R)^(n i)*s i*v i) ok.1,add_sub_cancel_left,
    mul_sum,mul_sum]
  apply sum_congr rfl
  intro i hi
  have h := (included n hn W l t ok i).mp (mem_Ico.mp hi).1
  rw [← mul_assoc,← mul_assoc,← pow_add,Nat.add_sub_of_le (show n t ≤ W+n i by omega),pow_add]
  ring

end Akita.DeltaClock
