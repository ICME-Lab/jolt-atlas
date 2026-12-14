import Akita.Multiplicities

/-! I0167. The verifier uses the same integer exponent as the witness
builder. The first update works on the original binary entries. -/
namespace Akita.CountRows
open Finset LowProjection TreeEndpoints

/--
id: F0897
from: [I0167, F0131, F0875]
keywords: [binary decomposition, completeness, multiplicity, little-endian bits]

Each integer below the capacity of a row reconstructs from its
little-endian bits. This applies to zero residuals and to boundary words.
-/
theorem decode (d x : ℕ) (cap : x < 2^d) :
    Multiplicities.mass (range d) (fun i => 2^i) x.testBit = x := by
  induction d generalizing x with
  | zero => simp [Multiplicities.mass, show x = 0 by simpa using cap]
  | succ d ih =>
    rw [pow_succ] at cap
    have rest := ih (x/2) (by omega)
    unfold Multiplicities.mass at *
    have cut : (∑ i ∈ range d, if x.testBit (i+1) then 2^(i+1) else 0) = x/2 * 2 := by
      conv => rhs; rw [← rest, sum_mul]
      refine sum_congr rfl fun i _ => ?_
      rw [Nat.testBit_add_one, pow_succ]
      split <;> simp
    rw [sum_range_succ',cut,Nat.testBit_zero]
    simp only [decide_eq_true_eq, pow_zero]
    split <;> omega

/--
id: F0898
from: [I0167, F0876, F0897]
keywords: [geometric series, exponent capacity, lookup argument]

The exponent budget is exactly one less than the next power.
-/
theorem budget (n : ℕ) : (∑ j ∈ range n, 2^j : ℕ) + 1 = 2^n := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ,pow_succ]; omega

variable {I F : Type*} [Field F]

/--
id: F0899
from: [I0167, F0867, F0885]
keywords: [bitness, curvature, first round, low-bit witness]

In the first round each bit column contributes either zero or
its own weight to the curvature. This uses no extension-field square.
-/
theorem first (a b : Bool) (w : F) :
    w * (SelectedKeys.bit b - SelectedKeys.bit a)^2 = if a = b then 0 else w := by
  cases a <;> cases b <;> simp [SelectedKeys.bit]

def err (s : Finset I) (w x : I → F) := ∑ i ∈ s, w i * (x i * (x i - 1))

/--
id: F0900
from: [I0167, F0722, F0899]
keywords: [projected bitness, sumcheck, weighted curvature]

Reuse the product-tree interpolation for bitness. The quadratic
updates from its previous two evaluations and a single weighted curvature.
-/
theorem lift (s : Finset I) (w a b : I → F) (t : F) :
    err s w (fun i => mix t (a i) (b i)) =
      quad t (err s w a) (err s w b) (∑ i ∈ s, w i * (b i - a i)^2) := by
  have h (i : I) : mix t (a i - 1) (b i - 1) = mix t (a i) (b i) - 1 := by
    unfold mix
    ring
  have d (i : I) : b i-1-(a i-1) = b i-a i := by ring
  have p := scalar s w a (fun i => a i-1) b (fun i => b i-1)
    (err s w a) (err s w b) rfl rfl t
  simp only [h,d] at p
  simpa only [err,pow_two] using p

/--
id: F0901
from: [I0167, F0894, F0900]
keywords: [linear forms, bitness, axis order, packed count]

The compressed low-coordinate state agrees exactly with the
per-bit polynomial when the high, bit-selection coordinates begin.
-/
theorem boundary (s : Finset I) (a b c : F) (u v w x : I → F) :
    (∑ i ∈ s, u i*x i)*a + (∑ i ∈ s, v i*x i)*b + err s w x*c =
      ∑ i ∈ s, x i * (u i*a + v i*b + w i*c*(x i-1)) := by
  unfold err
  rw [sum_mul, sum_mul, sum_mul, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0902
from: [I0167, F0739, F0896]
keywords: [table forest, communication, plane roots, equality rounds]

Width 32 per table at the join fixes all 16 rounds and their
endpoint costs. The private power factors are absent from the wire.
-/
theorem messages :
    (32 + ∑ j ∈ range 16, (2*(j+5)+1) : ℕ) = 448 ∧
    (448*16 : ℕ) = 7168 ∧ (6*7168+8192+12*16 : ℕ) = 51392 ∧
    (1572864-51392 : ℕ) = 1521472 ∧
    (3*65536*4-(3*7168+8192+96*16) : ℕ) = 755200 := by decide

end Akita.CountRows
