import Akita.CountRows

/-! I0256. Use a neutral leaf for every zero digit. -/
namespace Akita.BinaryTrace
open Finset Multiplicities
variable {I J R : Type*} [CommRing R]

/--
id: F1658
from: [I0256, F0877]
keywords: [binary multiplicity, neutral leaf, zero digit, root]

The affine gate on a digit contributes the field unit or the shifted key
raised to the indicated weight, even when the pole vanishes. -/
theorem gate (z i : R) (b : Bool) (w : ℕ) :
    (1 + SelectedKeys.bit b * (z-i-1))^w = (z-i)^(if b then w else 0) := by
  cases b <;> simp [SelectedKeys.bit]

/--
id: F1659
from: [I0256, F1658, F0878]
keywords: [binary multiplicity, grand product, table roots, dummy power]

The weighted product of the roots has no extra power to cancel. -/
theorem roots (z : R) (s : Finset I) (d : Finset J) (w : J → ℕ)
    (u : I → R) (b : I → J → Bool) :
    (∏ j ∈ d, (∏ i ∈ s, (1 + SelectedKeys.bit (b i j) * (z-u i-1)))^(w j)) =
      ∏ i ∈ s, (z-u i)^(mass d w (b i)) := by
  simp_rw [← prod_pow, gate]
  rw [prod_comm]
  simp_rw [prod_pow_eq_pow_sum]
  rfl

/--
id: F1660
from: [I0256, F0887, F0898]
keywords: [exact count, field characteristic, mass, equality, overflow]

After digit validity, the single field test enforces the public number of
keys over the naturals for a full 17-bit histogram with 32 digits per bin. -/
theorem exactTotal {F : Type*} [Field F] {p : ℕ} [CharP F p] (big : 2^49 ≤ p)
    (s : Finset I) (size : s.card = 2^17) (b : I → ℕ → Bool) (n : ℕ) (hn : n < 2^26)
    (ok : (∑ i ∈ s, (mass (range 32) (fun j => 2^j) (b i) : F)) = n) :
    (∑ i ∈ s, mass (range 32) (fun j => 2^j) (b i)) = n := by
  have h := CountRows.budget 32
  have limit : s.card * (∑ j ∈ range 32, 2^j : ℕ) < p := by rw [size]; omega
  simpa only [if_true] using Multiplicities.reflect (F := F) (p := p) s (range 32) (fun j => 2^j)
    b (fun _ => true) n limit (by omega) (by simp only [if_true]; exact ok)

/--
id: F1661
from: [I0256, I0216]
keywords: [copy axis, sibling gate, product interpolation, private correction]

Joining two pole copies after multiplying siblings changes the product
of their joined leaves by a term containing both digits. -/
theorem slope (a b z w x y t : R) :
    (1-t)*((1+a*(z-x-1))*(1+b*(z-y-1))) +
      t*((1+a*(w-x-1))*(1+b*(w-y-1))) =
    (1+a*((1-t)*z+t*w-x-1))*(1+b*((1-t)*z+t*w-y-1)) +
      t*(1-t)*(w-z)^2*a*b := by ring

/--
id: F1662
from: [I0256, F0891, F0893]
keywords: [rank decomposition, tensor product, first moment, multilinear extension]

At an arbitrary contraction against product weights, the public coefficient
of a bit needs only two masses and two unnormalized moments. -/
theorem coefficient (s : Finset I) (d : Finset J) (a x : I → R) (b y : J → R) (z : R) :
    (∑ i ∈ s, ∑ j ∈ d, a i * b j * (z-1-x i-1024*y j)) =
      ((z-1)*(∑ i ∈ s, a i) - ∑ i ∈ s, a i*x i) * (∑ j ∈ d, b j) -
      1024*(∑ i ∈ s, a i)*(∑ j ∈ d, b j*y j) := by
  simp only [mul_sum, sum_mul, ← sum_sub_distrib]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  ring

/--
id: F1663
from: [I0256, E02089, F1657]
keywords: [sparse challenge, signed accumulation, overflow, S16]

Four blocks of 31 signed terms from each of 200 source polynomials
permit a widened negation and a signed 32-bit response. -/
theorem response (s : Finset I) (n : s.card ≤ 200*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    |∑ i ∈ s, x i| < 2^30 := by
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const, nsmul_eq_mul]; omega

end Akita.BinaryTrace
