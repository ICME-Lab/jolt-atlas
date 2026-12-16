import Akita.OrbitProjection
import Mathlib.RingTheory.AdjoinRoot

/-! I0468. What a short product certificate implies when the inference
divisor is a second good prime. No bound on the decoded source is assumed. -/
namespace Akita.WeakDivision
open Finset Polynomial OrbitProjection
noncomputable section
variable {P q n d : ℕ} {J : Type*}

/--
id: F3196
from: [I0468, E03326]
keywords: [negacyclic convolution, integer lift, coefficient bound, sparse challenge]

A signed permutation of the input in any one coefficient obeys the same bound.
This also prices a digit recomposition with the powers of the source radix.
-/
theorem mass (s : Finset J) (c a : J → ℤ) (K T : ℤ)
    (ht : 0 ≤ T) (hc : ∑ j ∈ s, |c j| ≤ K) (ha : ∀ j ∈ s, |a j| ≤ T) :
    |∑ j ∈ s, c j * a j| ≤ K*T := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  refine le_trans ?_ (mul_le_mul_of_nonneg_right hc ht)
  rw [sum_mul]
  apply sum_le_sum
  intro j hj
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (ha j hj) (abs_nonneg _)

/--
id: F3197
from: [I0468, E03326]
keywords: [Akita, weak opening, product certificate, no wrap, divisibility]

Lift the multiplied identity without attempting to lift an inverse of the challenge.
-/
theorem integer (q : ℕ) (a z K B : ℤ) (hz : |z| ≤ B) (ha : |a| ≤ K)
    (room : K + (q:ℤ)*B < (P:ℤ))
    (eqn : (a : ZMod P) = (q : ZMod P) * (z : ZMod P)) :
    a = q*z := by
  have h : ((a-(q:ℤ)*z : ℤ) : ZMod P) = 0 := by push_cast; rw [eqn,sub_self]
  have hv : (P:ℤ) ∣ a-(q:ℤ)*z := (CharP.intCast_eq_zero_iff _ P _).mp h
  have small : |a-(q:ℤ)*z| < (P:ℤ) := by
    apply (abs_sub ..).trans_lt
    rw [abs_mul,abs_of_nonneg (by positivity : 0 ≤ (q:ℤ))]
    exact (add_le_add ha (mul_le_mul_of_nonneg_left hz (by positivity))).trans_lt room
  exact sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hv (by
    rw [← Int.ofNat_lt]
    simpa using small))

/--
id: F3198
from: [I0468, F2071, E03327]
keywords: [Akita, signed challenge, irreducible factors, secondary prime, unit difference]

One uniform pairwise coefficient limit suffices for all power-of-two carrier dimensions.
-/
theorem invert [Fact q.Prime] (mod8 : ∃ b, q = 5 + 8*b)
    (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    {S : Type*} [CommRing S] (f : (ZMod q)[X] →+* S)
    (rel : f (X^(2^(d+2)) + 1) = 0)
    (c e : Pair (2^(d+1))) (ne : c ≠ e) (large : 32 < q)
    (bound : ∀ i, |(c i).1-(e i).1| ≤ 4 ∧ |(c i).2-(e i).2| ≤ 4) :
    IsUnit (f (encode q c) - f (encode q e)) := by
  apply difference mod8 d hn r hr f rel _ ne
  intro i
  obtain ⟨h,k⟩ := bound i
  have t : (32:ℤ) < q := by exact_mod_cast large
  nlinarith only [t, (abs_le.mp h).1, (abs_le.mp h).2, (abs_le.mp k).1, (abs_le.mp k).2]

abbrev neg (q n : ℕ) := (X^n + 1 : (ZMod q)[X])
abbrev block (q n : ℕ) := AdjoinRoot (neg q n)
def image (q : ℕ) (a : Fin n → ℤ) : block q n :=
  AdjoinRoot.mk (neg q n) (side q a)

/--
id: F3199
from: [I0468, E03326]
keywords: [negacyclic ring, coefficient lift, polynomial quotient, divisibility]

An integer vector of length n that vanishes modulo Xⁿ+1 over the second field
is divisible coefficient by coefficient by the second prime.
-/
theorem decode [Fact q.Prime] (a : Fin n → ℤ) (h : image q a = 0) (i : Fin n) :
    (q:ℤ) ∣ a i := by
  have pos : 0 < n := Nat.zero_lt_of_lt i.isLt
  have mon : (neg q n).Monic := by
    simpa [neg] using (monic_X_pow_add_C (1 : ZMod q) (Nat.ne_of_gt pos))
  have deg : (side q a).natDegree < (neg q n).natDegree := by
    rw [show (neg q n).natDegree = n by simpa [neg] using
      (natDegree_X_pow_add_C (n:=n) (r:=(1 : ZMod q)))]
    refine Nat.lt_of_le_of_lt (m:=n-1) ?_ (by omega)
    refine natDegree_sum_le_of_forall_le _ _ fun j _ =>
      (natDegree_C_mul_le _ _).trans ((natDegree_X_pow_le _).trans (by omega))
  have zero : side q a = 0 := by
    by_contra bad
    exact AdjoinRoot.mk_ne_zero_of_natDegree_lt mon bad deg h
  have eqn := congrArg (fun p => Polynomial.coeff p i.val) zero
  apply (CharP.intCast_eq_zero_iff (ZMod q) q (a i)).mp
  simpa [side,finset_sum_coeff,Fin.val_inj] using eqn

/--
id: F3200
from: [I0468, F3197, F3199]
keywords: [weak certificate, quotient range, Akita, divisibility, independent modulus]

For one common divisor lift all multiplied coefficients first. Only then
cancel the unit in the secondary ring to recover unmultiplied divisibility.
-/
theorem clear [Fact q.Prime] (a v z : Fin n → ℤ) (alpha : block q n)
    (unit : IsUnit alpha) (product : image q v = alpha * image q a)
    (K B : ℤ) (hv : ∀ i, |v i| ≤ K) (hz : ∀ i, |z i| ≤ B)
    (room : K+(q:ℤ)*B < (P:ℤ))
    (cert : ∀ i, (v i : ZMod P) = (q:ZMod P) * (z i:ZMod P)) :
    ∀ i, (q:ℤ) ∣ a i := by
  have h (i : Fin n) : (v i : ZMod q) = 0 := by
    rw [integer q (v i) (z i) K B (hz i) (hv i) room (cert i)]
    push_cast
    simp
  apply decode
  apply unit.mul_right_inj.mp
  rw [← product,mul_zero]
  simp [image, side, h]

/--
id: F3201
from: [I0468, F3200]
keywords: [integer quotient, exact rounding, Akita, causal inference]

Once the numerator after residual subtraction is divisible, the old field
equation pins the claimed source to the genuine integer quotient. Use a
separate bound on the numerator to recover any needed magnitude estimate.
-/
theorem recover [Fact P.Prime] (q : ℕ) (pos : 0 < q) (nz : (q:ZMod P) ≠ 0)
    (a z : ℤ) (u : ZMod P) (small : |a| ≤ (q:ℤ)*z)
    (div : (q:ℤ) ∣ a) (eqn : (a:ZMod P) = (q:ZMod P)*u) :
    ∃ k : ℤ, a = q*k ∧ u = (k:ZMod P) ∧ |k| ≤ z := by
  obtain ⟨k,rfl⟩ := div
  refine ⟨k,rfl,?_,?_⟩
  · push_cast at eqn
    exact (mul_left_cancel₀ nz eqn).symm
  · rw [abs_mul,abs_of_nonneg (by positivity : 0 ≤ (q:ℤ))] at small
    exact le_of_mul_le_mul_left small (by positivity : 0 < (q:ℤ))

/--
id: F3202
from: [I0468, E03328, E03330]
keywords: [Lucas certificate, secondary modulus, 32-bit prime, stride]

The stride prime has a short factorization certificate for its predecessor.
-/
theorem stridePrime : Nat.Prime 4294639621 := by
  apply lucas_primality _ 10
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro p hp h
  rw [show 4294639621 - 1 = 2*(2*(3*(3*(5*(17*(43*(127*257))))))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 5),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 17),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 43),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 127),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 257)] at h
  rcases h with h|h|h|h|h|h|h|h|h <;> subst p <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F3203
from: [I0468, E03329, E03330]
keywords: [stride, secondary modulus, square root of minus one, coefficient bound]

The selected secondary field and the conservative signed schedule envelope
admit over forty million output units per coefficient.
-/
theorem price :
    (756680911 : ZMod 4294639621)^2 = -1 ∧
    4294639621 = 5 + 8*536829952 ∧
    4294639621 = 65535*65531+65536 ∧
    (102*40792310+134479359:ℤ)*4294639621 < 18446744073709551557 ∧
    18446744073709551557 ≤ (102*40792311+134479359:ℤ)*4294639621 := by
  constructor
  · reduce_mod_char
  · norm_num

end
end Akita.WeakDivision
