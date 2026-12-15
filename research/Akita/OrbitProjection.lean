import Akita.Carrier
import Akita.Fold
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Fintype.Sigma

/-! I0296. Short projections in a family of negacyclic rings. -/
namespace Akita.OrbitProjection
open Polynomial
set_option maxRecDepth 4096
variable {p m k : ℕ}

/--
id: F2066
from: [I0296, I0051, E02411]
keywords: [two-adic valuation, multiplicative order, power of two]

Every squaring increases the valuation of the difference from one
by exactly one when p is five modulo eight.
-/
theorem valuation (hp : ∃ b, p = 5 + 8*b) (r : ℕ) :
    ∃ b : ℕ, p^(2^r) = 1 + 2^(r+2)*(2*b+1) := by
  induction r with
  | zero =>
    obtain ⟨b, rfl⟩ := hp
    exact ⟨b, by norm_num; ring⟩
  | succ r ih =>
    obtain ⟨b, hb⟩ := ih
    refine ⟨b + 2^r*(2*b+1)^2, ?_⟩
    rw [pow_succ (2:ℕ) r, pow_mul, hb]
    ring

/--
id: F2067
from: [I0296, F2066]
keywords: [root of unity, irreducible factor, modular exponent]

The two powers required for the degree of each cyclotomic factor.
-/
theorem powers (hp : ∃ b, p = 5 + 8*b) (r : ℕ) :
    (p : ZMod (2^(r+3)))^(2^r) ≠ 1 ∧ (p : ZMod (2^(r+3)))^(2^(r+1)) = 1 := by
  obtain ⟨b, hb⟩ := valuation hp r
  obtain ⟨c, hc⟩ := valuation hp (r+1)
  constructor
  · rw [← Nat.cast_pow, hb, Nat.cast_add, Nat.cast_one, ne_eq, add_eq_left,
      CharP.cast_eq_zero_iff _ (2^(r+3))]
    intro h
    rw [show 2^(r+3) = 2^(r+2)*2 by ring] at h
    have := Nat.dvd_of_mul_dvd_mul_left (by positivity : 0 < 2^(r+2)) h
    omega
  · rw [← Nat.cast_pow, hc, Nat.cast_add, Nat.cast_one, add_eq_left,
      CharP.cast_eq_zero_iff _ (2^(r+3))]
    exact dvd_mul_right _ _

abbrev Pair (m : ℕ) := Fin m → ℤ × ℤ

noncomputable def side (p : ℕ) (a : Fin m → ℤ) : (ZMod p)[X] :=
  ∑ i, C (a i : ZMod p) * X ^ i.val

noncomputable def encode (p : ℕ) (a : Pair m) : (ZMod p)[X] :=
  side p (fun i => (a i).1) + X ^ m * side p (fun i => (a i).2)

private theorem coeff_side (a : Fin m → ℤ) (i : Fin m) :
    (side p a).coeff i.val = (a i : ZMod p) := by
  simp [side, finset_sum_coeff, Fin.val_inj]

private theorem deg_side (a : Fin m → ℤ) : (side p a).natDegree ≤ m-1 := by
  apply natDegree_sum_le_of_forall_le
  intro i _
  exact (natDegree_C_mul_le _ _).trans (natDegree_X_pow_le _ |>.trans (by omega))

/--
id: F2068
from: [I0296, I0051]
keywords: [Gaussian norm, modular lift, half polynomial]

A short pair cannot cancel at a square root of minus one.
-/
theorem pair_zero {r : ZMod p} (hr : r^2 = -1) (a b : ℤ)
    (small : a^2 + b^2 < (p : ℤ)) (h : (a : ZMod p) + r * (b : ZMod p) = 0) :
    a = 0 ∧ b = 0 := by
  have e : ((a^2 + b^2 : ℤ) : ZMod p) = 0 := by
    push_cast
    rw [eq_neg_of_add_eq_zero_left h, neg_sq, mul_pow, hr]
    ring
  have z := Int.eq_zero_of_dvd_of_nonneg_of_lt (by positivity) small
    ((CharP.intCast_eq_zero_iff _ p _).mp e)
  constructor <;> nlinarith [sq_nonneg a, sq_nonneg b]

private theorem factors (m : ℕ) (r : ZMod p) (hr : r^2 = -1) :
    (X^m - C r) * (X^m - C (-r)) = (X^(m*2) + 1 : (ZMod p)[X]) := by
  rw [map_neg, sub_neg_eq_add, mul_comm, ← sq_sub_sq, ← pow_mul, ← map_pow, hr, map_neg, map_one]
  simp

def Close (p : ℕ) (a b : Pair m) : Prop :=
  ∀ i, ((a i).1 - (b i).1)^2 + ((a i).2 - (b i).2)^2 < (p : ℤ)

/--
id: F2069
from: [I0296, F2068]
keywords: [polynomial divisor, split coefficients, negacyclic challenge]

Either half-factor dividing the difference would force all pairs to coincide.
-/
theorem exclude [Fact p.Prime] (hm : 0 < m) (r : ZMod p) (hr : r^2 = -1)
    {a b : Pair m} (short : Close p a b) (ne : a ≠ b) :
    ¬ (X^m - C r) ∣ encode p a - encode p b := by
  intro hd
  let l := side p (fun i => (a i).1) - side p (fun i => (b i).1)
  let u := side p (fun i => (a i).2) - side p (fun i => (b i).2)
  have dvd : X^m - C r ∣ l + C r * u := by
    rw [show l + C r * u = encode p a - encode p b - (X^m - C r) * u by
      unfold l u encode
      ring]
    exact dvd_sub hd (dvd_mul_right _ _)
  have deg (x y : Fin m → ℤ) : (side p x - side p y).natDegree ≤ m-1 :=
    (natDegree_sub_le _ _).trans (max_le (deg_side _) (deg_side _))
  have low : (l + C r * u).natDegree ≤ m-1 :=
    (natDegree_add_le _ _).trans (max_le (deg _ _) ((natDegree_C_mul_le _ _).trans (deg _ _)))
  have he := eq_zero_of_dvd_of_natDegree_lt dvd
    (by rw [natDegree_X_pow_sub_C]; omega)
  apply ne
  funext i
  have eq := congrArg (fun f : (ZMod p)[X] => f.coeff i.val) he
  simp only [l, u, coeff_add, coeff_sub, coeff_C_mul, coeff_side, coeff_zero] at eq
  obtain ⟨e1,e2⟩ := pair_zero hr _ _ (short i) (by simpa only [Int.cast_sub] using eq)
  exact Prod.ext (sub_eq_zero.mp e1) (sub_eq_zero.mp e2)

/--
id: F2070
from: [I0296, F2067]
keywords: [cyclotomic factor, irreducible binomial, prime field]

The factors for a power-of-two orbit of length at least four each
have half the full degree.
-/
theorem irreducible [Fact p.Prime] (hp : ∃ b, p = 5 + 8*b)
    (d : ℕ) (hn : ¬p ∣ 2^(d+3)) (r : ZMod p) (hr : r^2 = -1) :
    Irreducible (X^(2^(d+1)) - C r) := by
  apply ZMod.irreducible_of_dvd_cyclotomic_of_natDegree hn
  · rw [cyclotomic_prime_pow_eq_geom_sum Nat.prime_two, Finset.sum_range_succ,
      Finset.sum_range_one, pow_zero, pow_one, add_comm (1 : (ZMod p)[X])]
    exact ⟨_, by rw [factors _ r hr, ← pow_succ]⟩
  · rw [natDegree_X_pow_sub_C]
    symm
    apply orderOf_eq_prime_pow (p := 2) (n := d)
    · intro he
      apply (powers hp d).1
      simpa only [Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime, Units.val_one]
        using congrArg Units.val he
    · apply Units.ext
      simpa only [Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime, Units.val_one]
        using (powers hp d).2

/--
id: F2071
from: [I0296, F2069, F2070]
keywords: [unit difference, negacyclic subring, power-of-two orbit, ring homomorphism]

Every pair satisfying the local squared bound differs by a unit,
including in any larger commutative ring respecting the same relation.
-/
theorem difference [Fact p.Prime] (hp : ∃ b, p = 5 + 8*b)
    (d : ℕ) (hn : ¬p ∣ 2^(d+3)) (r : ZMod p) (hr : r^2 = -1)
    {S : Type*} [CommRing S] (f : (ZMod p)[X] →+* S)
    (rel : f (X^(2^(d+2)) + 1) = 0) {a b : Pair (2^(d+1))} (short : Close p a b) (ne : a ≠ b) :
    IsUnit (f (encode p a) - f (encode p b)) := by
  have each (v : ZMod p) (hv : v^2 = -1) :
      IsCoprime (encode p a - encode p b) (X^(2^(d+1)) - C v) :=
    ((irreducible hp d hn v hv).coprime_iff_not_dvd.mpr
      (exclude (by positivity) v hv short ne)).symm
  have hc := ((each r hr).mul_right (each (-r) ((neg_sq r).trans hr))).map f
  rw [factors _ r hr, ← pow_succ, rel, map_sub] at hc
  exact hc.isUnit_of_dvd (dvd_zero _)

abbrev Slot (m : ℕ) := Fin m × Bool
abbrev Choice (m k : ℕ) :=
  Σ s : ↥((Finset.univ : Finset (Slot m)).powersetCard k), (↥s.val → Bool)

def digit (c : Choice m k) (j : Slot m) : ℤ :=
  if hj : j ∈ c.1.val then if c.2 ⟨j,hj⟩ then 1 else -1 else 0

def word (c : Choice m k) : Pair m :=
  fun i => (digit c (i,false), digit c (i,true))

/--
id: F2072
from: [I0296]
keywords: [fixed-weight support, signed sparse challenge, entropy]

Counting all supports and sign assignments without any nonce filter.
-/
theorem count (m k : ℕ) : Fintype.card (Choice m k) = Nat.choose (m*2) k * 2^k := by
  rw [Fintype.card_sigma]
  have each (s : ↥((Finset.univ : Finset (Slot m)).powersetCard k)) :
      Fintype.card (↥s.val → Bool) = 2^k := by
    rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_coe,
      (Finset.mem_powersetCard.mp s.property).2]
  simp_rw [each]
  simp [Slot, Finset.card_powersetCard, Fintype.card_prod]

/--
id: F2073
from: [I0296]
keywords: [signed sparse challenge, support recovery, injective encoding]

No two choices lead to the same signed polynomial before reduction.
-/
theorem distinct : Function.Injective (word (m := m) (k := k)) := by
  rintro ⟨s,x⟩ ⟨t,y⟩ h
  have he (j : Slot m) : digit (k := k) ⟨s,x⟩ j = digit (k := k) ⟨t,y⟩ j := by
    rcases j with ⟨i,_|_⟩
    · exact congrArg Prod.fst (congrFun h i)
    · exact congrArg Prod.snd (congrFun h i)
  have st : s = t := by
    apply Subtype.ext
    ext j
    specialize he j
    by_cases a : j ∈ s.val <;> by_cases b : j ∈ t.val <;> simp [digit,a,b] at he ⊢
    all_goals split at he <;> norm_num at he
  subst t
  have eq : x = y := by
    funext j
    specialize he j.val
    simp [digit,j.property] at he
    split at he <;> split at he <;> simp_all
  rw [eq]

abbrev prime := 18446744073709551557

/--
id: F2074
from: [I0296, F0049, F2071, F2073]
keywords: [Akita, prime64, signed rotation, challenge difference]

In particular every pair of distinct choices works on the 128-coordinate orbit.
-/
theorem unit128 {S : Type*} [CommRing S] (f : (ZMod prime)[X] →+* S)
    (rel : f (X^128 + 1) = 0) (a b : Choice 64 k) (ne : a ≠ b) :
    IsUnit (f (encode prime (word a)) - f (encode prime (word b))) := by
  letI : Fact (Nat.Prime prime) := ⟨Carrier.prime64⟩
  apply difference (p := prime) ⟨2305843009213693944, by decide⟩ 5 (by decide)
    2296021864060584341 (by decide) f rel _ (distinct.ne ne)
  have bd (x : Choice 64 k) (j : Slot 64) : -1 ≤ digit x j ∧ digit x j ≤ 1 := by
    unfold digit
    split
    · split <;> norm_num
    · norm_num
  intro i
  simp only [word]
  have l := bd a (i,false)
  have t := bd a (i,true)
  have u := bd b (i,false)
  have v := bd b (i,true)
  have sm (x y : ℤ) (hx : -1 ≤ x ∧ x ≤ 1) (hy : -1 ≤ y ∧ y ≤ 1) : (x-y)^2 ≤ 4 := by
    have lo : -2 ≤ x-y := by omega
    have hi : x-y ≤ 2 := by omega
    nlinarith
  exact lt_of_le_of_lt (add_le_add (sm _ _ l u) (sm _ _ t v)) (by decide)

/--
id: F2075
from: [I0296, F0010, F2072, F2074]
keywords: [Akita, matrix projection, collision count, arbitrary discrepancy, sparse shifts]

The full independent signed-support experiment misses a fixed nonzero
row-vector discrepancy on at most one in more than 2^129 choices.
No distribution on the discrepancy is required.
-/
theorem projected {S I V : Type*} [CommRing S] [Fintype I] [DecidableEq I]
    [AddCommGroup V] [Module S V] (f : (ZMod prime)[X] →+* S)
    (rel : f (X^128 + 1) = 0) {x y : I → V} (ne : x ≠ y)
    (good : Finset (I → Choice 64 31))
    (eq : ∀ t ∈ good, Fold.response ((fun a => f (encode _ (word a))) ∘ t) x =
      Fold.response ((fun a => f (encode _ (word a))) ∘ t) y) :
    good.card * 1046949673839956231392050469602223718400 ≤
      Fintype.card (I → Choice 64 31) := by
  have h := Fold.collision_count (fun a : Choice 64 31 => f (encode _ (word a)))
    (unit128 f rel) ne good eq
  rw [count] at h
  have big : Nat.choose (64 * 2) 31 * 2^31 =
      1046949673839956231392050469602223718400 := by
    norm_num [Nat.choose_eq_factorial_div_factorial, Nat.factorial]
  rw [big] at h
  exact h

end Akita.OrbitProjection
