import Akita.WeakDivision
import Mathlib.RingTheory.Polynomial.Cyclotomic.Roots

/-! I0469. Recover integer dyadic quotients from a short product
and a few low bits inside the remainder address. -/
namespace Akita.DyadicLift
open Polynomial Finset
noncomputable section

abbrev neg (n : ℕ) := (X^n + 1 : ℤ[X])
abbrev R (n : ℕ) := AdjoinRoot (neg n)
abbrev x (n : ℕ) : R n := AdjoinRoot.root (neg n)

variable {d n : ℕ}

private theorem mon (hn : 0 < n) : (neg n).Monic := by
  simpa [neg] using (monic_X_pow_add_C (1 : ℤ) hn.ne')

private theorem relation (n : ℕ) : (x n)^n = -1 := by
  have h := AdjoinRoot.mk_self (f:=neg n)
  rw [show neg n = X^n + 1 from rfl, map_add, map_pow, map_one, AdjoinRoot.mk_X] at h
  exact eq_neg_of_add_eq_zero_left h

/--
id: F3204
from: [I0469, E03336]
keywords: [negacyclic ring, cyclotomic polynomial, prime, integer domain]

The quotient of the integer polynomial ring has no zero divisors.
-/
theorem domain (d : ℕ) : IsDomain (R (2^d)) := by
  apply AdjoinRoot.isDomain_of_prime
  have h := cyclotomic.irreducible (show 0 < 2^(d+1) by positivity)
  rw [cyclotomic_prime_pow_eq_geom_sum Nat.prime_two, Finset.sum_range_succ,
    Finset.sum_range_one, pow_zero,
    pow_one, add_comm] at h
  exact h.prime

/--
id: F3205
from: [I0469, E03336]
keywords: [ramification, negacyclic polynomial, lifting, powers of two]

For a root of x^(2^d) = -1, each doubled exponent gives the next
power of the uniformizer dividing x^m-1.
-/
theorem down {A : Type*} [CommRing A] (w : A) (r : w^(2^d) = -1) (k : ℕ) (hk : k ≤ d) :
    (w-1)^(2^k) ∣ w^(2^k)-1 := by
  induction k with
  | zero => simp
  | succ k ih =>
    have prev := ih (by omega)
    have low : w^(2^k)-1 ∣ w^(2^d)-1 := by
      obtain ⟨t,e⟩ := pow_dvd_pow (2:ℕ) (show k ≤ d by omega)
      rw [e, pow_mul]
      simpa using sub_dvd_pow_sub_pow (w^(2^k)) 1 t
    have plus : (w-1)^(2^k) ∣ w^(2^k)+1 := by
      convert dvd_sub prev (prev.trans low) using 1
      rw [r]
      ring
    rw [pow_succ, pow_mul, pow_mul, sq ( (w-1)^(2^k)), show (w^(2^k))^2-1 =
      (w^(2^k)-1)*(w^(2^k)+1) by ring]
    exact mul_dvd_mul prev plus

/--
id: F3206
from: [I0469, F3205, E03336]
keywords: [ramification, power of two, negacyclic ring, uniformizer]

Both divisibilities relating the integer two and the uniformizer power.
-/
theorem ramified {A : Type*} [CommRing A] (w : A) (r : w^(2^d) = -1) :
    (w-1)^(2^d) ∣ (2:A) ∧ (2:A) ∣ (w-1)^(2^d) := by
  constructor
  · have h := down w r d le_rfl
    rw [r, show (-1:A)-1 = -2 by ring, dvd_neg] at h
    exact h
  have h (k : ℕ) : (2:A) ∣ (w-1)^(2^k) - (w^(2^k)-1) := by
    induction k with
    | zero => simp
    | succ k ih =>
      obtain ⟨u,e⟩ := ih
      have he := sub_eq_iff_eq_add.mp e
      rw [pow_succ, pow_mul, pow_mul, he]
      exact ⟨2*u^2 + 2*u*(w^(2^k)-1) - w^(2^k)+1, by ring⟩
  have ht := h d
  rw [r, show (-1:A)-1 = -2 by ring, sub_neg_eq_add] at ht
  simpa using dvd_sub ht (dvd_refl (2:A))

/--
id: F3207
from: [I0469, F3206, E03336]
keywords: [prime element, negacyclic ring, evaluation, parity]

Evaluation at one in the two-element field detects divisibility by x-1.
-/
theorem uniformizer (d : ℕ) : Prime (x (2^d)-1) := by
  let m := 2^d
  have hm : 0 < m := by unfold m; positivity
  let f := neg m
  have rel : f.eval₂ (Int.castRingHom (ZMod 2)) 1 = 0 := by
    simp [f,neg]
    decide
  let g := AdjoinRoot.lift _ _ rel
  have zero : g (x m-1) = 0 := by simp [x,g,f,AdjoinRoot.lift_root]
  have htwo : (x m-1) ∣ (2:R m) :=
    (dvd_pow_self _ hm.ne').trans (ramified (x m) (d:=d) (relation m)).1
  have hn : (2:R m) ≠ 0 := by
    have hd : (2:ℤ[X]).natDegree < f.natDegree := by
      rw [show f.natDegree = m by simpa [f,neg] using
        (natDegree_X_pow_add_C (n:=m) (r:=(1:ℤ)))]
      simpa using hm
    simpa only [map_ofNat] using AdjoinRoot.mk_ne_zero_of_natDegree_lt (mon hm) (by norm_num : (2:ℤ[X]) ≠ 0) hd
  have ker (a : R m) (ha : g a = 0) : x m-1 ∣ a := by
    induction a using AdjoinRoot.induction_on
    rename_i p
    have div : X-C (1:ℤ) ∣ p-C (p.eval 1) := dvd_iff_isRoot.mpr (by simp [IsRoot])
    have left := _root_.map_dvd (AdjoinRoot.mk f) div
    simp only [map_sub, map_one, AdjoinRoot.mk_X] at left
    have h : (↑(p.eval 1) : ZMod 2) = 0 := by
      have h' := eval₂_at_apply (p:=p) (Int.castRingHom (ZMod 2)) 1
      rw [map_one] at h'
      exact h'.symm.trans ha
    have e := (CharP.intCast_eq_zero_iff (ZMod 2) 2 _).mp h
    have u := _root_.map_dvd ((AdjoinRoot.mk f).comp C) e
    simp only [RingHom.comp_apply, Nat.cast_ofNat] at u
    simpa using dvd_add left (htwo.trans u)
  refine ⟨fun h => hn (zero_dvd_iff.mp (h ▸ htwo)), ?_, ?_⟩
  · intro hu
    have hv := hu.map g
    exact hv.ne_zero zero
  · intro a b hb
    have h : g a * g b = 0 := by
      rw [←map_mul]
      exact zero_dvd_iff.mp (zero ▸ _root_.map_dvd g hb)
    exact (mul_eq_zero.mp h).imp (ker a) (ker b)

/--
id: F3208
from: [I0469, E03333]
keywords: [prime power, cancellation, unknown valuation, divisibility]

Removing an unknown factor with valuation at most a loses
at most a powers, including the case a=0.
-/
theorem subtract {A : Type*} [CommMonoidWithZero A] [IsCancelMulZero A]
    {p u v : A} (hp : Prime p) (a b : ℕ)
    (small : ¬ p^(a+1) ∣ u) (prod : p^(a+b) ∣ u*v) : p^b ∣ v := by
  induction a generalizing u with
  | zero =>
    rw [pow_one] at small
    rw [zero_add] at prod
    exact hp.pow_dvd_of_dvd_mul_left b small prod
  | succ a ih =>
    by_cases h : p ∣ u
    · obtain ⟨t,rfl⟩ := h
      apply ih (u:=t)
      · intro ht
        rw [pow_succ' p (a+1)] at small
        exact small (mul_dvd_mul_left p ht)
      · rw [Nat.succ_add, pow_succ', mul_assoc] at prod
        exact (mul_dvd_mul_iff_left hp.ne_zero).mp prod
    · exact (pow_dvd_pow p (by omega : b ≤ a.succ+b)).trans
        (hp.pow_dvd_of_dvd_mul_left _ h prod)

/--
id: F3209
from: [I0469, F3204, F3206, F3207, F3208, E03333]
keywords: [dyadic division, weak product, Akita, uniformizer, integer lift]

A short multiplier cannot hide a nonintegral dyadic quotient when
s extra powers of two are present in the integer product.
-/
theorem dyadic (s k : ℕ) {a u : R (2^d)} (small : ¬(2:R (2^d))^s ∣ a)
    (prod : (2:R (2^d))^(s+k) ∣ a*u) : (2:R (2^d))^k ∣ u := by
  letI := domain d
  let p := x (2^d)-1
  obtain ⟨h₁,h₂⟩ := ramified (d:=d) (x (2^d)) (relation (2^d))
  have hn : ¬p^(2^d*s+1) ∣ a := by
    intro h
    have hh := pow_dvd_pow_of_dvd h₂ s
    rw [←pow_mul] at hh
    exact small (hh.trans ((pow_dvd_pow p (by omega : 2^d*s ≤ 2^d*s+1)).trans h))
  have ht := pow_dvd_pow_of_dvd h₁ (s+k)
  rw [←pow_mul, Nat.mul_add] at ht
  have h := pow_dvd_pow_of_dvd h₂ k
  rw [←pow_mul] at h
  exact h.trans (subtract (uniformizer d) _ _ hn (ht.trans prod))

def poly (a : Fin n → ℤ) : ℤ[X] := ∑ i, C (a i)*X^i.val
def word (a : Fin n → ℤ) : R n := AdjoinRoot.mk (neg n) (poly a)

/--
id: F3210
from: [I0469, E03336]
keywords: [coefficient decoder, power basis, negacyclic integer ring, divisibility]

Divisibility by an integer in the quotient ring entails the same
integer divisibility in every coordinate of its canonical word.
-/
theorem coordinates (a : Fin n → ℤ) (t : ℤ) (h : (t:R n) ∣ word a) (i : Fin n) :
    t ∣ a i := by
  have pos : 0 < n := Nat.zero_lt_of_lt i.isLt
  have deg : (poly a).natDegree < (neg n).natDegree := by
    rw [show (neg n).natDegree = n by simpa [neg] using
      (natDegree_X_pow_add_C (n:=n) (r:=(1:ℤ)))]
    refine Nat.lt_of_le_of_lt (m:=n-1) ?_ (by omega)
    refine natDegree_sum_le_of_forall_le _ _ fun j _ =>
      (natDegree_C_mul_le _ _).trans ((natDegree_X_pow_le _).trans (by omega))
  have lt : (poly a).degree < (neg n).degree := degree_lt_degree deg
  let l := AdjoinRoot.modByMonicHom (mon pos)
  obtain ⟨z,hz⟩ := h
  rw [← zsmul_eq_mul] at hz
  have he := map_zsmul ((lcoeff ℤ i.val).comp l) t z
  rw [←hz, zsmul_eq_mul] at he
  simp only [LinearMap.comp_apply,lcoeff_apply,l, word, AdjoinRoot.modByMonicHom_mk, (modByMonic_eq_self_iff (mon pos)).mpr lt] at he
  refine ⟨(l z).coeff i.val, ?_⟩
  simpa [poly,finset_sum_coeff,Fin.val_inj,l] using he

/--
id: F3211
from: [I0469, F3197, F3209, F3210, E03334]
keywords: [Akita, dyadic integer division, weak certificate, low bits, coefficient lift]

Combine the field congruences, a single exact integer convolution and
one bounded nonzero multiplier coefficient. The conclusion drops s bits.
-/
theorem clear {P : ℕ} (s k : ℕ) (a u v z : Fin (2^d) → ℤ) (j : Fin (2^d))
    (short : a j ≠ 0 ∧ |a j| < (2:ℤ)^s)
    (convolution : word v = word a * word u)
    (K B : ℤ) (hv : ∀ i, |v i| ≤ K) (hz : ∀ i, |z i| ≤ B)
    (room : K + (2:ℤ)^(s+k)*B < (P:ℤ))
    (cert : ∀ i, (v i:ZMod P) = (2:ZMod P)^(s+k)*(z i:ZMod P)) :
    ∀ i, (2:ℤ)^k ∣ u i := by
  have sm : ¬(2:R (2^d))^s ∣ word a := by
    intro h
    have e : (↑((2:ℤ)^s):R (2^d)) ∣ word a := by push_cast; exact h
    have m := coordinates a ((2:ℤ)^s) e j
    exact short.1 (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs m (by
      rw [←Int.ofNat_lt]
      simpa [abs_of_pos (by positivity : 0 < (2:ℤ)^s)] using short.2))
  have eq (i) : v i = (2:ℤ)^(s+k)*z i := by
    simpa using WeakDivision.integer (P:=P) (2^(s+k)) (v i) (z i) K B (hz i) (hv i)
      (by simpa using room) (by simpa using cert i)
  have pr : (2:R (2^d))^(s+k) ∣ word a * word u := by
    rw [←convolution]
    exact _root_.map_dvd (AdjoinRoot.mk (neg _))
      (show (2:ℤ[X])^(s+k) ∣ poly v from by
        refine ⟨poly z, ?_⟩
        simp [poly,eq,mul_sum,mul_assoc])
  have h := dyadic s k sm pr
  apply coordinates
  push_cast
  exact h

/--
id: F3212
from: [I0469, E03334]
keywords: [dyadic rounding, interval, low bits, quotient, enlarged remainder]

If the enlarged remainder is valid and divisibility has been proved
at the original scale then the table label restores the whole quotient.
-/
theorem label (N X D H : ℤ) (dp : 0 < D)
    (x0 : 0 ≤ X) (x1 : X < H*D) (div : D ∣ N-X) :
    0 ≤ X/D ∧ X/D < H ∧ N/D = (N-X)/D + X/D ∧ N%D = X%D := by
  obtain ⟨u,hu⟩ := div
  have he : N = X + u*D := by rw [mul_comm]; omega
  rw [he,Int.add_mul_ediv_right _ _ dp.ne',Int.add_mul_emod_self_right]
  rw [show X+u*D-X=u*D by ring,Int.mul_ediv_cancel u dp.ne']
  exact ⟨Int.ediv_nonneg x0 dp.le,(Int.ediv_lt_iff_lt_mul dp).mpr x1,add_comm _ _,rfl⟩

end
end Akita.DyadicLift
