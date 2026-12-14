import Mathlib.NumberTheory.LucasPrimality
import Mathlib.RingTheory.Polynomial.Cyclotomic.Factorization
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.ReduceModChar
import Mathlib.Tactic.Linarith

/-! Unit differences for the degree-64 negacyclic challenge ring. A
challenge is represented by its lower and upper 32 signed coefficients.
A ring homomorphism covers both the carrier and its embedding into a
larger ring. There is no assumption that the carrier is a field. -/

namespace Akita.Carrier
open Polynomial

private theorem factor64 : Nat.Prime 5594472617641 := by
  apply lucas_primality _ 13
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro q hp h
  rw [show 5594472617641 - 1 = 2*(2*(2*(3*(5*(1427*(2131*15331)))))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 5),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 1427),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 2131),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 15331)] at h
  rcases h with h|h|h|h|h|h|h|h <;> subst q <;> simp only [Nat.reduceSub, Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F0049
from: [I0051]
keywords: [Akita, coefficient ring, 64-bit prime, Lucas certificate]

Lucas certificate for the 64-bit Akita base modulus.
-/
theorem prime64 : Nat.Prime 18446744073709551557 := by
  apply lucas_primality _ 2
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro q hp h
  rw [show 18446744073709551557 - 1 = 2*(2*(11*(137*(547*5594472617641)))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 11),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 137),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 547),
    Nat.prime_dvd_prime_iff_eq hp factor64] at h
  rcases h with h|h|h|h|h|h <;> subst q <;> simp only [Nat.reduceSub, Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

/--
id: F0050
from: [I0051]
keywords: [Akita, coefficient ring, 32-bit prime, Lucas certificate]

Lucas certificate for the 32-bit Akita base modulus.
-/
theorem prime32 : Nat.Prime 4294967197 := by
  apply lucas_primality _ 6
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro q hp h
  rw [show 4294967197 - 1 = 2*(2*(3*(13*(67*(163*2521))))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 13),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 67),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 163),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 2521)] at h
  rcases h with h|h|h|h|h|h|h <;> subst q <;> simp only [Nat.reduceSub, Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

variable {p : ℕ}

noncomputable def half (p : ℕ) (a : Fin 32 → ℤ) : (ZMod p)[X] :=
  ∑ i, C (a i : ZMod p) * X ^ i.val

abbrev Digits := Fin 32 → ℤ × ℤ

noncomputable def encode (p : ℕ) (a : Digits) : (ZMod p)[X] :=
  half p (fun i => (a i).1) + X ^ 32 * half p (fun i => (a i).2)

def Small (a : Digits) : Prop :=
  ∀ i, (-2 ≤ (a i).1 ∧ (a i).1 ≤ 2) ∧ (-2 ≤ (a i).2 ∧ (a i).2 ≤ 2)

private theorem half_coeff (a : Fin 32 → ℤ) (i : Fin 32) :
    (half p a).coeff i.val = (a i : ZMod p) := by
  simp [half, finset_sum_coeff, Fin.val_inj]

private theorem half_deg (a : Fin 32 → ℤ) : (half p a).natDegree ≤ 31 := by
  apply natDegree_sum_le_of_forall_le
  intro i _
  exact (natDegree_C_mul_le _ _).trans (natDegree_X_pow_le _ |>.trans (by omega))

private theorem small_pair (hp : 32 < p) {r : ZMod p} (hr : r^2 = -1)
    (a b : ℤ) (ha : -4 ≤ a ∧ a ≤ 4) (hb : -4 ≤ b ∧ b ≤ 4)
    (h : (a : ZMod p) + r * (b : ZMod p) = 0) : a = 0 ∧ b = 0 := by
  have e : ((a^2 + b^2 : ℤ) : ZMod p) = 0 := by
    push_cast
    rw [eq_neg_of_add_eq_zero_left h, neg_sq, mul_pow, hr]
    ring
  have low : a^2 + b^2 < (p : ℤ) := by
    have : (32 : ℤ) < p := by exact_mod_cast hp
    nlinarith [ha.1, ha.2, hb.1, hb.2]
  have zero := Int.eq_zero_of_dvd_of_nonneg_of_lt (by positivity) low
    ((CharP.intCast_eq_zero_iff _ p _).mp e)
  constructor <;> nlinarith [sq_nonneg a, sq_nonneg b]

private theorem factorization (r : ZMod p) (hr : r^2 = -1) :
    (X^32 - C r) * (X^32 - C (-r)) = (X^64 + 1 : (ZMod p)[X]) := by
  rw [map_neg, sub_neg_eq_add, mul_comm, ← sq_sub_sq, ← pow_mul, ← map_pow, hr, map_neg, map_one]
  simp

private theorem no_factor [Fact p.Prime] (hp : 32 < p) (r : ZMod p) (hr : r^2 = -1)
    {a b : Digits} (ha : Small a) (hb : Small b) (ne : a ≠ b) :
    ¬ (X^32 - C r) ∣ encode p a - encode p b := by
  intro hd
  let l := half p (fun i => (a i).1) - half p (fun i => (b i).1)
  let u := half p (fun i => (a i).2) - half p (fun i => (b i).2)
  have dvd : X^32 - C r ∣ l + C r * u := by
    rw [show l + C r * u = encode p a - encode p b - (X^32 - C r) * u by
      unfold l u encode
      ring]
    exact dvd_sub hd (dvd_mul_right _ _)
  have deg (x y : Fin 32 → ℤ) : (half p x - half p y).natDegree ≤ 31 :=
    (natDegree_sub_le _ _).trans (max_le (half_deg _) (half_deg _))
  have low : (l + C r * u).natDegree ≤ 31 :=
    (natDegree_add_le _ _).trans (max_le (deg _ _) ((natDegree_C_mul_le _ _).trans (deg _ _)))
  have he := eq_zero_of_dvd_of_natDegree_lt dvd
    (by rw [natDegree_X_pow_sub_C]; exact Nat.lt_succ_of_le low)
  apply ne
  funext i
  have eq := congrArg (fun f : (ZMod p)[X] => f.coeff i.val) he
  simp only [l, u, coeff_add, coeff_sub, coeff_C_mul, half_coeff, coeff_zero] at eq
  have ma := ha i
  have mb := hb i
  obtain ⟨e1,e2⟩ := small_pair hp hr ((a i).1 - (b i).1) ((a i).2 - (b i).2)
    (by omega) (by omega) (by simpa only [Int.cast_sub] using eq)
  exact Prod.ext (sub_eq_zero.mp e1) (sub_eq_zero.mp e2)

private theorem factor_irr [h : Fact p.Prime] (hn : ¬p ∣ 128)
    (h16 : (p : ZMod 128)^16 ≠ 1) (h32 : (p : ZMod 128)^32 = 1)
    (r : ZMod p) (hr : r^2 = -1) : Irreducible (X^32 - C r) := by
  apply ZMod.irreducible_of_dvd_cyclotomic_of_natDegree hn
  · rw [show 128 = 2^(6+1) by decide, cyclotomic_prime_pow_eq_geom_sum Nat.prime_two,
      Finset.sum_range_succ, Finset.sum_range_one, pow_zero, pow_one, add_comm]
    exact ⟨_, (factorization r hr).symm⟩
  · rw [natDegree_X_pow_sub_C]
    symm
    apply orderOf_eq_prime_pow (p := 2) (n := 4)
    · intro he
      apply h16
      simpa only [Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime, Units.val_one]
        using congrArg Units.val he
    · apply Units.ext
      simpa only [Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime, Units.val_one]
        using h32

private theorem carrier_unit [Fact p.Prime] (hp : 128 < p)
    (h16 : (p : ZMod 128)^16 ≠ 1) (h32 : (p : ZMod 128)^32 = 1)
    (r : ZMod p) (hr : r^2 = -1) {S : Type*} [CommRing S] (f : (ZMod p)[X] →+* S)
    (relation : f (X^64 + 1) = 0) {a b : Digits} (ha : Small a) (hb : Small b) (ne : a ≠ b) :
    IsUnit (f (encode p a) - f (encode p b)) := by
  have each (v : ZMod p) (hv : v^2 = -1) : IsCoprime (encode p a - encode p b) (X^32 - C v) :=
    ((factor_irr (Nat.not_dvd_of_pos_of_lt (by decide) hp) h16 h32 v hv).coprime_iff_not_dvd.mpr
      (no_factor (by omega) v hv ha hb ne)).symm
  have hc := ((each r hr).mul_right (each (-r) ((neg_sq r).trans hr))).map f
  rw [factorization r hr, relation, map_sub] at hc
  exact hc.isUnit_of_dvd (dvd_zero _)

/--
id: F0051
from: [I0051, F0007, F0049]
keywords: [Akita, coefficient ring, fp64 unit difference]

Distinct small coefficient vectors differ by a unit in the fp64
degree-64 carrier and under any unital embedding preserving its relation.
-/
theorem unit64 {S : Type*} [CommRing S] (f : (ZMod 18446744073709551557)[X] →+* S)
    (rel : f (X^64 + 1) = 0) {a b : Digits} (ha : Small a) (hb : Small b) (ne : a ≠ b) :
    IsUnit (f (encode _ a) - f (encode _ b)) := by
  letI : Fact (Nat.Prime 18446744073709551557) := ⟨prime64⟩
  exact carrier_unit (by decide) (by decide) (by decide) 2296021864060584341
    (by decide) f rel ha hb ne

/--
id: F0052
from: [I0051, F0007, F0050]
keywords: [Akita, coefficient ring, fp32 unit difference]

The same carrier property holds over fp32, independently of how
many signed LLM values can be packed into one base-field element.
-/
theorem unit32 {S : Type*} [CommRing S] (f : (ZMod 4294967197)[X] →+* S)
    (rel : f (X^64 + 1) = 0) {a b : Digits} (ha : Small a) (hb : Small b) (ne : a ≠ b) :
    IsUnit (f (encode _ a) - f (encode _ b)) := by
  letI : Fact (Nat.Prime 4294967197) := ⟨prime32⟩
  exact carrier_unit (by decide) (by decide) (by decide) 983270775
    (by decide) f rel ha hb ne

end Akita.Carrier
