import Akita.RectangularStride

/-! I0549. Cancel the other multipliers before applying the radix bound. -/
namespace Akita.PrimeKeys
open Finset WeakCheckpoint PackedDivision WeakPairs
noncomputable section
variable {n m q d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def Detect (q : ℕ) (e : Fin n → ℤ) : Prop := WeakDivision.image q e = 0 → e = 0

/--
id: F3695
from: [I0549, F3199, F3544, E03854, E03856]
keywords: [secondary prime, coefficient decoding, signed discrepancy]

It suffices to bound the vector before the extra convolutions.
-/
theorem short [Fact q.Prime] (e : Fin n → ℤ) (bound : ∀ i, |e i| < (q:ℤ)) :
    Detect q e := by
  intro zero
  funext i
  have a := WeakDivision.decode _ zero i
  exact abs_eq_zero.mp (Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _)
    (bound i) ((dvd_abs _ _).mpr a))

/--
id: F3696
from: [I0549, F3237, F3240, F3546, F3695, E03854, E03856]
keywords: [independent multiplier, negacyclic convolution, cancellation, unit]

The detection implication survives multiplication by a unit at q.
-/
theorem cross [NeZero n] (a e : Fin n → ℤ) (h : Detect q e)
    (unit : IsUnit (WeakDivision.image q a)) : Detect q (conv a e) := by
  intro z
  rw [multiply,← mul_zero (WeakDivision.image q a)] at z
  rw [h (unit.mul_right_inj.mp z)]
  funext i
  simp [conv,rotate,PackedDivision.sign]

def Certificate (q : ℕ) (g : WeakDivision.block P n) (v : Fin n → F)
    (r : Fin n → ℤ) (B : ℤ) (need : Prop) : Prop :=
  ∃ e : Fin n → ℤ, (∀ i, |e i| ≤ B) ∧
    g * WeakDivision.image P (WeakCheckpoint.repr v-r) = WeakDivision.image P e ∧
    (need → Detect q e)

/--
id: F3697
from: [I0549, F3545, F3695, E03856]
keywords: [weak response, discrepancy, small prime, final digit]

An ordinary weak discrepancy suffices at the start. The last digit
need not be smaller than the radix.
-/
theorem start [Fact q.Prime] {g : WeakDivision.block P n} {v : Fin n → F}
    {r : Fin n → ℤ} {B : ℤ} {need : Prop} (h : Scaled g v r B)
    (small : need → B < (q:ℤ)) : Certificate q g v r B need := by
  obtain ⟨e,b,a⟩ := h
  exact ⟨e,b,a,fun t => short e (fun i => (b i).trans_lt (small t))⟩

/--
id: F3698
from: [I0549, F3236, F3237, F3546, F3696, F3697, E03854, E03856]
keywords: [multiple carriers, weak product, response bound, prime radix]

Each extra multiplier increases the lift budget while preserving
detection at the original radix.
-/
theorem align [NeZero n] {g : WeakDivision.block P n} {v : Fin n → F}
    {r : Fin n → ℤ} {B : ℤ} {need : Prop} (h : Certificate q g v r B need)
    (a : Fin n → ℤ) (L : ℤ) (ha : ∑ i, |a i| ≤ L) (pos : 0 ≤ B)
    (unit : need → IsUnit (WeakDivision.image q a)) :
    Certificate q (WeakDivision.image P a*g) v r (L*B) need := by
  obtain ⟨e,b,t,u⟩ := h
  exact ⟨conv a e,cost a e L B pos ha b,by rw [mul_assoc,t,multiply],
    fun c => cross a e (u c) (unit c)⟩

private theorem red (e : Fin n → ℤ) (div : ∀ i, (q:ℤ) ∣ e i) :
    WeakDivision.image q e = 0 := by
  have h (i) : (e i : ZMod q)=0 := (CharP.intCast_eq_zero_iff (ZMod q) q _).mpr (div i)
  simp [WeakDivision.image,OrbitProjection.side,h]

/--
id: F3699
from: [I0549, F3544, F3695, F3696, E03856]
keywords: [radix descent, vector divisibility, final digit, heterogeneous bound]

Detect all but the last digit. No bound on their crossed magnitudes
is required after the integer equation is known.
-/
theorem descend (hq : 0 < q) (f : Fin m → Fin n → ℤ)
    (h : ∀ j, j.val+1 < m → Detect q (f j))
    (z : ∀ i, ∑ j, (q:ℤ)^j.val*f j i = 0) : ∀ j, f j = 0 := by
  induction m with
  | zero => intro j; exact Fin.elim0 j
  | succ m ih =>
    simp only [Fin.sum_univ_succ,Fin.val_zero,pow_zero,one_mul,Fin.val_succ,
      pow_succ',mul_assoc,←mul_sum] at z
    have a : f 0 = 0 := by
      by_cases m0 : m=0
      · subst m
        funext i
        simpa using z i
      apply h 0 (by simp;omega)
      apply red
      intro i
      rw [eq_neg_of_add_eq_zero_left (z i)]
      exact dvd_neg.mpr (dvd_mul_right _ _)
    have tail (i) : ∑ j : Fin m, (q:ℤ)^j.val*f j.succ i=0 := by
      have e := z i
      rw [a,Pi.zero_apply,zero_add] at e
      exact (mul_eq_zero.mp e).resolve_left (by omega)
    intro j
    refine Fin.cases a (ih (fun i => f i.succ) (fun i l => h i.succ ?_) tail) j
    simpa using l

private theorem expand (K : ℤ) (e : Fin m → Fin n → ℤ) :
    WeakDivision.image P (mix K e) =
      ∑ j, (K:WeakDivision.block P n)^j.val * WeakDivision.image P (e j) := by
  simp only [WeakDivision.image,OrbitProjection.side,mix,Int.cast_sum,Int.cast_mul,
    Int.cast_pow,map_sum,map_mul,map_pow,sum_mul,mul_assoc,mul_sum]
  exact sum_comm

/--
id: F3700
from: [I0549, F0049, F3199, F3548, F3697, F3698, F3699, E03854, E03856]
keywords: [Akita, independent weak products, matching, prime radix, deterministic key]

With one common lifted product assembled from the individual
certificates, the pointwise mixed matches force all coordinates.
-/
theorem recover (hq : 0 < q) (B : Fin m → ℤ)
    (room : ∑ j, (q:ℤ)^j.val * B j < (P:ℤ))
    (g : WeakDivision.block P n) (unit : IsUnit g)
    (v : Fin m → Fin n → F) (r : Fin m → Fin n → ℤ)
    (h : ∀ j, Certificate q g (v j) (r j) (B j) (j.val+1<m))
    (eq : ∀ i, ∑ j, (q:F)^j.val * (v j i - (r j i:F)) = 0) :
    ∀ j i, v j i = (r j i:F) := by
  choose f bound rel detect using h
  have src : WeakDivision.image P (mix q (fun j => WeakCheckpoint.repr (v j) - r j)) = 0 := by
    have t (i) : (mix q (fun j => WeakCheckpoint.repr (v j) - r j) i:F) = 0 := by
      simpa [mix,WeakCheckpoint.repr] using eq i
    simp [WeakDivision.image,OrbitProjection.side,t]
  have total : WeakDivision.image P (mix q f) = 0 := by
    rw [expand,←mul_zero g,←src,expand,mul_sum]
    exact sum_congr rfl fun j _ => by rw [mul_left_comm g,rel]
  have each : ∀ j, f j=0 := by
    apply descend hq f detect
    intro i
    have lt : |mix q f i| < (P:ℤ) := by
      apply lt_of_le_of_lt _ room
      apply (abs_sum_le_sum_abs _ _).trans
      refine sum_le_sum fun j _ => ?_
      rw [abs_mul,abs_of_nonneg (pow_nonneg (by omega : 0 ≤ (q:ℤ)) _)]
      exact mul_le_mul_of_nonneg_left (bound j i) (by positivity)
    exact abs_eq_zero.mp (Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _) lt
      ((dvd_abs _ _).mpr (WeakDivision.decode _ total i)))
  intro j i
  have zero : WeakDivision.image P (WeakCheckpoint.repr (v j)-r j)=0 := by
    apply unit.mul_right_inj.mp
    rw [rel,each,mul_zero]
    simp [WeakDivision.image,OrbitProjection.side]
  have div := (CharP.intCast_eq_zero_iff F P _).mpr (WeakDivision.decode _ zero i)
  simpa [WeakCheckpoint.repr,sub_eq_zero] using div

/--
id: F3701
from: [I0549, F0049, E03855]
keywords: [Lucas certificate, small prime, proof key]

The fixed radix has a Lucas certificate with base two.
-/
theorem prime : Nat.Prime 306877 := by
  apply lucas_primality _ 2
  · simp only [Nat.reduceSub]
    reduce_mod_char
  intro l hp h
  rw [show 306877 - 1 = 2*(2*(3*(107*239))) by decide] at h
  simp only [hp.dvd_mul, Nat.prime_dvd_prime_iff_eq hp Nat.prime_two,
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 3),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 107),
    Nat.prime_dvd_prime_iff_eq hp (by norm_num : Nat.Prime 239)] at h
  rcases h with h|h|h|h|h <;> subst l <;> simp only [Nat.reduceSub,Nat.reduceDiv] <;>
    reduce_mod_char
  all_goals decide

local instance : Fact (Nat.Prime 306877) := ⟨prime⟩

/--
id: F3702
from: [I0549, F3239, F3547, F3701, E03855]
keywords: [carrier unit, weak multiplier, two characteristics, negacyclic ring]

The same nonzero mass-62 multiplier is a unit in both rings.
-/
theorem units (a : Fin (size d) → ℤ) (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 62) :
    IsUnit (WeakDivision.image P a) ∧ IsUnit (WeakDivision.image 306877 a) := by
  have hn : ¬306877 ∣ 2^(d+3) := fun h =>
    (by decide : ¬306877 ∣ (2:ℕ)) (prime.dvd_of_dvd_pow h)
  exact ⟨WeakPairs.invert a ne (by omega),PackedDivision.unit d a 62
    ⟨38359,by decide⟩ hn 128564 (by decide) ne ha (by decide)⟩

/--
id: F3703
from: [I0549, F3700, F3702, O0240, E03855]
keywords: [three coordinates, six bits, response caps, crossed sum]

Sufficient budgets for three independent small responses or two
larger responses with three matched coordinates.
-/
theorem budgets : let K : ℤ := 306877
    let small : ℤ := 32767+62*32
    let large : ℤ := 298935+62*128
    small<K ∧ large<K ∧ (1+K+K^2)*(62*62*small)<P ∧ (1+K+K^2)*(62*large)<P := by
  decide

end
end Akita.PrimeKeys
