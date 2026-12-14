import Akita.SelectedKeys
import Akita.WeightedRound
import Akita.Poles

/-! I0167. The word at table row i and exponent bit j is either i or
zero. A zero bit adds a known factor of z to the weighted product.
The only bitmap is that of occupied weighted bins. -/
namespace Akita.Multiplicities
open Finset
variable {I J R : Type*} [CommRing R]

def mass (d : Finset J) (w : J → ℕ) (b : J → Bool) :=
  ∑ j ∈ d, if b j then w j else 0

/--
id: F0875
from: [I0167, F0867]
keywords: [binary multiplicity, bit complement, exponent]

A binary plane and its complement exhaust the exponent budget.
-/
theorem complement (d : Finset J) (w : J → ℕ) (b : J → Bool) :
    mass d w b + mass d w (fun j => !(b j)) = ∑ j ∈ d, w j := by
  unfold mass
  rw [← sum_add_distrib]
  exact sum_congr rfl fun j _ => by cases h : b j <;> simp [h]

/--
id: F0876
from: [I0167, F0875]
keywords: [global count, complement, zero factor, lookup argument]

Summing the complement bits counts every dummy factor, even in row zero.
-/
theorem missing (s : Finset I) (d : Finset J) (w : J → ℕ) (b : I → J → Bool) :
    (∑ i ∈ s, mass d w (fun j => !(b i j))) =
      s.card * (∑ j ∈ d, w j) - (∑ i ∈ s, mass d w (b i)) := by
  have h := sum_congr (s₁ := s) (s₂ := s) rfl (fun i _ => complement d w (b i))
  rw [sum_add_distrib, sum_const, smul_eq_mul] at h
  omega

/--
id: F0877
from: [I0167, F0830]
keywords: [shifted word, zero bit, exponentiation, product tree]

The weight of a zero bit gives a public power, independent of its row.
-/
theorem plane (z u : R) (b : Bool) (w : ℕ) :
    (z - u * SelectedKeys.bit b)^w =
      (z-u)^(if b then w else 0) * z^(if !b then w else 0) := by
  cases b <;> simp [SelectedKeys.bit]

/--
id: F0878
from: [I0167, F0876, F0877]
keywords: [histogram, grand product, binary exponent, multiplicity]

Square and multiply of the plane roots equals a histogram product
times a single known power after the total has been checked.
-/
theorem roots (z : R) (s : Finset I) (d : Finset J) (w : J → ℕ)
    (u : I → R) (b : I → J → Bool) (n : ℕ) (total : ∑ i ∈ s, mass d w (b i) = n) :
    (∏ j ∈ d, (∏ i ∈ s, (z - u i * SelectedKeys.bit (b i j)))^(w j)) =
      (∏ i ∈ s, (z-u i)^(mass d w (b i))) * z^(s.card*(∑ j ∈ d, w j)-n) := by
  simp_rw [← prod_pow, plane]
  rw [prod_comm]
  simp_rw [prod_mul_distrib, prod_pow_eq_pow_sum]
  rw [← total, ← missing]
  rfl

/--
id: F0879
from: [I0167, F0878]
keywords: [square and multiply, Horner evaluation, binary exponent]

Horner evaluation from the most significant plane implements powers
1, 2, 4 and so on without exposing any intermediate exponent.
-/
theorem square (xs : List R) :
    xs.foldr (fun a p => a * p^2) 1 =
      (xs.zipIdx.map (fun v => v.1 ^ (2^v.2))).prod := by
  suffices h : ∀ (ys : List R) (j : ℕ),
      (ys.foldr (fun a p => a * p^2) 1)^(2^j) =
      ((ys.zipIdx j).map (fun v => v.1 ^ (2^v.2))).prod by
    simpa using h xs 0
  intro ys
  induction ys with
  | nil => simp
  | cons a ys ih =>
    intro j
    simp only [List.foldr_cons, List.zipIdx_cons, List.map_cons, List.prod_cons, mul_pow]
    rw [← pow_mul, ← pow_succ', ih]

/--
id: F0880
from: [I0167, F0878]
keywords: [bitmap, quotient support, product restoration]

A public occupied bin contributes one copy of its factor.
The remaining exponent stays in the bit commitment.
-/
theorem restore (s : Finset I) (z : R) (u : I → R) (c : I → ℕ) (a : I → Bool) :
    (∏ i ∈ s, (z-u i)^(c i + (if a i then 1 else 0))) =
      (∏ i ∈ s, (z-u i)^(c i)) * ∏ i ∈ s, if a i then z-u i else 1 := by
  simp_rw [pow_add]
  rw [prod_mul_distrib]
  congr 1
  exact prod_congr rfl fun i _ => by cases a i <;> simp

/--
id: F0881
from: [I0167, F0880]
keywords: [weighted bins, bitmap, exact support, nonnegative count]

The full integer multiplicity is positive precisely where the public
bitmap says to read a weighted residue. No count inverse is needed.
-/
theorem support (s : Finset I) (c : I → ℕ) (a : I → Bool)
    (off : ∑ i ∈ s, (if a i then 0 else c i) = 0) (i : I) (hi : i ∈ s) :
    0 < c i + (if a i then 1 else 0) ↔ a i = true := by
  have h := (sum_eq_zero_iff_of_nonneg
    (fun j (_ : j ∈ s) => Nat.zero_le (if a j then 0 else c j))).mp off i hi
  cases ha : a i <;> simp_all

/--
id: F0882
from: [I0167, F0881]
keywords: [counterexample, support test, total multiplicity]

The off-support guard is independent of the total. In this example
a residual occurrence is assigned to the wrong support.
-/
theorem shifted :
    let a : Bool → Bool := id
    let c : Bool → ℕ := fun i => if i then 0 else 1
    (∑ i, c i) + (∑ i, if a i then 1 else 0) = 2 ∧
    (∑ i, if a i then 0 else c i) = 1 := by decide

variable {F : Type*} [Field F]

/--
id: F0883
from: [I0167, F0877]
keywords: [zero challenge, collision, dummy factor]

A zero comparison point need not detect a false product when there
is an unused digit. This guard is independent of the bit test.
-/
theorem zeroPoint (x y : F) (k : ℕ) (h : 0 < k) :
    x * 0^k = y * 0^k := by
  simp [zero_pow h.ne']

/--
id: F0884
from: [I0167, F0878, F0883]
keywords: [product cancellation, nonzero point, exponent]

At a nonzero comparison point the extra exponent does not increase
the collision degree for a fixed pair of products.
-/
theorem cancel (x y z : F) (k : ℕ) (hz : z ≠ 0) :
    x * z^k = y * z^k ↔ x = y := ⟨mul_right_cancel₀ (pow_ne_zero k hz), fun h => by rw [h]⟩

/--
id: F0885
from: [I0167, F0867]
keywords: [bitness, field equality, digit extraction]

The terminal bit test in the commitment field gives a genuine
Boolean table, including bits attached to the zero row.
-/
theorem unpack (v : I → J → F) (h : ∀ i j, v i j * (v i j - 1) = 0) :
    ∃ b : I → J → Bool, ∀ i j, v i j = SelectedKeys.bit (b i j) := by
  choose b hb using fun i j => (SelectedKeys.binary (v i j)).mp (h i j)
  exact ⟨b,hb⟩

/--
id: F0886
from: [I0167, F0875]
keywords: [integer bound, exponent budget, subtotal]

Boolean digits impose an integer bound on every subtotal.
-/
theorem capacity (s : Finset I) (d : Finset J) (w : J → ℕ) (b : I → J → Bool)
    (a : I → Bool) :
    (∑ i ∈ s, if a i then mass d w (b i) else 0) ≤ s.card*(∑ j ∈ d, w j) := by
  have h := sum_congr (s₁ := s) (s₂ := s) rfl (fun i _ => complement d w (b i))
  rw [sum_add_distrib, sum_const, smul_eq_mul] at h
  refine le_trans (b := ∑ i ∈ s, mass d w (b i)) (sum_le_sum fun i _ => ?_) (by omega)
  cases a i <;> simp

/--
id: F0887
from: [I0167, F0881, F0886]
keywords: [field characteristic, integer equality, counts, wraparound]

The two linear tests in the proof field imply the same equalities
over the naturals when the capacity and both targets fit.
-/
theorem reflect {p : ℕ} [CharP F p] (s : Finset I) (d : Finset J)
    (w : J → ℕ) (b : I → J → Bool) (a : I → Bool) (n : ℕ)
    (lim : s.card*(∑ j ∈ d, w j) < p) (hn : n < p)
    (ok : (∑ i ∈ s, if a i then (mass d w (b i) : F) else 0) = n) :
    (∑ i ∈ s, if a i then mass d w (b i) else 0) = n := by
  refine CharP.natCast_injOn_Iio F p (lt_of_le_of_lt (capacity s d w b a) lim) hn ?_
  push_cast
  exact ok

open Polynomial

/--
id: F0888
from: [I0167, F0878]
keywords: [polynomial degree, product, multiplicity bound]

The table product without dummy factors has degree at most the
checked number of keys.
-/
theorem degree (s : Finset I) (u : I → F) (m : I → ℕ) :
    (∏ i ∈ s, (X-C (u i))^(m i)).natDegree ≤ ∑ i ∈ s, m i := by
  refine (natDegree_prod_le _ _).trans (sum_le_sum fun i _ => ?_)
  exact natDegree_pow_le.trans (by simp)

/--
id: F0889
from: [I0167, F0666, F0888]
keywords: [table membership, product polynomial, invalid key, zero residue]

A key outside the table separates the two products by evaluating
at that key, even if its lookup coefficient was zero.
-/
theorem outside (s : Finset I) (t : Finset J) (u : I → F) (m : I → ℕ) (a : J → F)
    (j : J) (hj : j ∈ t) (bad : ∀ i ∈ s, a j ≠ u i) :
    (∏ k ∈ t, (X-C (a k))) ≠ ∏ i ∈ s, (X-C (u i))^(m i) := by
  intro h
  have e := congrArg (eval (a j)) h
  simp only [eval_prod, eval_pow, eval_sub, eval_X, eval_C] at e
  rw [prod_eq_zero hj (by simp)] at e
  exact (prod_ne_zero_iff.mpr fun i hi => pow_ne_zero (m i) (sub_ne_zero.mpr (bad i hi))) e.symm

/--
id: F0890
from: [I0167, F0884, F0888, F0889]
keywords: [interactive soundness, collision bound, product test]

After cancelling the public powers, a false product can pass at
most n nonzero points, conditional on the established mass and bits.
-/
theorem risk (a b : F[X]) (n k : ℕ) (ha : a.natDegree ≤ n) (hb : b.natDegree ≤ n)
    (bad : a ≠ b) (points : Finset F) (nz : ∀ z ∈ points, z ≠ 0)
    (ok : ∀ z ∈ points, a.eval z * z^k = b.eval z * z^k) :
    points.card ≤ n := by
  by_contra! h
  exact bad (eq_of_natDegree_lt_card_of_eval_eq' a b points
    (fun z hz => (cancel _ _ _ k (nz z hz)).mp (ok z hz))
    (lt_of_le_of_lt (max_le ha hb) h))

/--
id: F0891
from: [I0167, F0718, F0734]
keywords: [root interpolation, product tree, endpoints, sumcheck]

A pair of root interpolations can supply the prior endpoints at
the first retained tree depth.
-/
theorem split (s : Finset I) (w a b : I → R) (x : R) :
    (∑ i ∈ s, w i * (a i + x * (b i - a i))) =
      (∑ i ∈ s, w i * a i) + x*((∑ i ∈ s, w i * b i)-(∑ i ∈ s, w i * a i)) := by
  rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0892
from: [I0167, F0852]
keywords: [multilinear extension, diagonal correction, index-weighted read]

An address contributes i times its selected bit before extension.
Two independently interpolated factors lose the following correction.
-/
theorem diagonal (i j a b r : R) :
    (1-r)*i*a + r*j*b - ((1-r)*i+r*j)*((1-r)*a+r*b) =
      r*(1-r)*(i-j)*(a-b) := by ring

/--
id: F0893
from: [I0167, F0892]
keywords: [equality polynomial, first moment, slot coefficient]

The coefficient of the terminal digit read is the unnormalized first
moment of two equality weights. An added bit of place value d requires
only the mass and the old moment, with no divisions.
-/
theorem moment (s : Finset I) (w u : I → R) (p q d : R) :
    (∑ i ∈ s, ((1-p)*(1-q)*w i*u i + p*q*w i*(u i+d))) =
      SelectedKeys.eqBit p q * (∑ i ∈ s, w i * u i) + p*q*d * (∑ i ∈ s, w i) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [SelectedKeys.eqBit]
  ring

/--
id: F0894
from: [I0167, F0855, F0885]
keywords: [sumcheck, degree bound, bitness, state]

One column of the joint test consists of a public linear coefficient
and equality-weighted bitness. It fits the existing cubic state round.
-/
theorem cubic (a b w : F[X]) (ha : a.natDegree ≤ 1) (hb : b.natDegree ≤ 1)
    (hw : w.natDegree ≤ 1) :
    (b*(a + w*(b-1))).natDegree ≤ 3 := by
  have v : (b-1).natDegree ≤ 1 := (natDegree_sub_le _ _).trans (max_le hb (by simp))
  have u : (w*(b-1)).natDegree ≤ 2 := natDegree_mul_le.trans (Nat.add_le_add hw v)
  have h := (natDegree_add_le a (w*(b-1))).trans (max_le (ha.trans (by decide : 1 ≤ 2)) u)
  exact natDegree_mul_le.trans (Nat.add_le_add hb h)

/--
id: F0895
from: [I0167, F0894]
keywords: [cubic interpolation, endpoint sum, state, sumcheck]

The degree-two part of a state round can still reconstruct its
third sample after removing the endpoint sum of both cubic components.
-/
theorem join (a b c q₀ q₁ q₂ q₃ : R) :
    let p := fun x : R => a + b*x + c*x^2
    let total := p 0 + p 1 + (q₀+q₁)
    p 3 + q₃ = p 0 + 3 * (p 2 - (total - (q₀+q₁) - p 0)) + q₃ ∧
    p 2 + q₂ = (a+2*b+4*c) + q₂ := by
  dsimp
  constructor <;> ring

/--
id: F0896
from: [I0167, F0840, F0856, F0886]
keywords: [Qwen3-0.6B, witness size, range check, multiplicities, capacity]

Exact counts for six tables at height 1,024 with 32-bit counts.
The upper bound even leaves room for a public copy on occupied rows.
-/
theorem size :
    (65536*(2^32-1)+65536 : ℕ) = 2^48 ∧
    (2^48 : ℕ) < 2^64-59 ∧
    (6*65536*4 : ℕ) = 1572864 ∧ (65536/8 : ℕ) = 8192 ∧
    (6*32*65536*2 : ℕ) = 25165824 ∧ (6*32*65536 : ℕ) = 12*1024*1024 ∧
    (4*57*1024*1024 : ℕ) < 2^28 ∧ (28*8*1024*1024 : ℕ) < 2^28 ∧
    (7*(200*1024*128+8*1024*1024)+12*1024*1024 : ℕ) < 2^28 := by decide

end Akita.Multiplicities
