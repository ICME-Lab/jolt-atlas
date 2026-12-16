import Akita.ShortRectangle

/-! I0503. One polynomial carrying the deterministic column order. -/
namespace Akita.OrderedFilter
open Finset

def atD (u : ℕ → ℤ) (t j : ℕ) := if j ≤ t then u (t-j) else 0
def conv (s : Finset ℕ) (a u : ℕ → ℤ) (t : ℕ) :=
  ∑ j ∈ s, atD u t j * a j
def charge (s : Finset ℕ) (a u : ℕ → ℤ) (t : ℕ) :=
  ∑ j ∈ s, if atD u t j = 0 then 0 else |a j|

/--
id: F3399
from: [I0503, F3153, F3333, E03553, E03555]
keywords: [first difference, support only, public sign, binary filter]

Once the signs are fixed, every first disagreement is a unit,
including when the denominator has small prime factors.
-/
theorem first (u v : ℕ → ℤ) (neq : u ≠ v)
    (binary : ∀ k, u k = v k ∨ |u k-v k| = 1) :
    ∃ k, ((u-v) k=1 ∨ (u-v) k = -1) ∧ ∀ m < k, (u-v) m=0 := by
  have h : ∃ k, u k ≠ v k := by
    by_contra! e
    exact neq (funext e)
  refine ⟨Nat.find h,?_,?_⟩
  · have a := (binary _).resolve_left (Nat.find_spec h)
    simp only [Pi.sub_apply]
    rcases le_total (u (Nat.find h) - v (Nat.find h)) 0 with b|b
    · rw [abs_of_nonpos b] at a
      omega
    rw [abs_of_nonneg b] at a
    exact Or.inl a
  intro m hm
  simp only [Pi.sub_apply,sub_eq_zero]
  exact not_not.mp (Nat.find_min h hm)

/--
id: F3400
from: [I0503, F3150, F3158, F3399, E03553, E03554, E03555]
keywords: [monomial column, triangular convolution, composite divisor, leading obstruction]

The first nondivisible column survives multiplication by the first
nonzero signed digit. Coefficients of larger columns disappear.
-/
theorem survives (s : Finset ℕ) (a d : ℕ → ℤ) (q : ℤ) (j k : ℕ) (mem : j ∈ s)
    (bad : ¬q ∣ a j) (prior : ∀ i ∈ s, i < j → q ∣ a i)
    (unit : d k=1 ∨ d k = -1) (lower : ∀ m < k, d m=0) :
    ¬q ∣ conv s a d (j+k) := by
  unfold conv
  rw [← sum_erase_add _ _ mem]
  have rest : q ∣ ∑ i ∈ s.erase j, atD d (j+k) i * a i := by
    apply dvd_sum
    intro i hi
    obtain ⟨ne,h⟩ := mem_erase.mp hi
    by_cases earlier : i < j
    · exact dvd_mul_of_dvd_right (prior i h earlier) _
    have zero : atD d (j+k) i = 0 := by
      unfold atD
      split
      · exact lower _ (by omega)
      rfl
    simp [zero]
  intro both
  have u := (dvd_add_right rest).mp both
  have b : atD d (j+k) j = d k := by simp [atD]
  rcases unit with one|one <;> apply bad <;> simpa [b,one] using u

/--
id: F3401
from: [I0503, F3155, F3400, E03553, E03554]
keywords: [overlap count, sparse polynomial, weighted envelope, coefficient bound]

Only active shifts contribute to the lift budget at a coefficient.
-/
theorem price (s : Finset ℕ) (a d : ℕ → ℤ) (t : ℕ) (short : ∀ k, |d k| ≤ 1) :
    |conv s a d t| ≤ charge s a d t := by
  unfold conv charge
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  split
  · rename_i h
    simp [h]
  have h : |atD d t i| ≤ 1 := by
    unfold atD
    split
    · exact short _
    simp
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right h (abs_nonneg _)).trans_eq (one_mul _)

/--
id: F3402
from: [I0503, F0058, F3157, F3158, F3400, F3401, E03553, E03554, E03555]
keywords: [coefficient lift, two responses, row divisibility, dyadic denominator]

Two short replies are impossible. This needs room only at one degree.
-/
theorem exclude {p : ℕ} (s : Finset ℕ) (a d : ℕ → ℤ) (q K x y : ℤ) (j k : ℕ)
    (nonneg : 0 ≤ q) (mem : j ∈ s) (bad : ¬q ∣ a j)
    (prior : ∀ i ∈ s, i < j → q ∣ a i)
    (unit : d k=1 ∨ d k = -1) (lower : ∀ m < k, d m=0)
    (short : ∀ m, |d m| ≤ 1) (hx : |x| ≤ K) (hy : |y| ≤ K)
    (room : 2*K*q + charge s a d (j+k) < (p:ℤ))
    (eq : ((q*(x-y) : ℤ) : ZMod p) = (conv s a d (j+k) : ZMod p)) :
    False := by
  have h := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ p).mp eq
  have v := price s a d (j+k) short
  have z : |q*(x-y)| ≤ 2*K*q := by
    rw [abs_mul,abs_of_nonneg nonneg,mul_comm]
    apply mul_le_mul_of_nonneg_right _ nonneg
    rw [abs_le] at hx hy ⊢
    omega
  rw [abs_le] at z v
  have b := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs h (by omega)
  apply survives s a d q j k mem bad prior unit lower
  rw [sub_eq_zero.mp b]
  exact dvd_mul_right _ _

/--
id: F3403
from: [I0503, F3158, F3399, F3400, F3402, E03555]
keywords: [conditional uniqueness, binary support, polynomial response, short coefficient]

After fixing every other row, a bad numerator row allows at most
one passing word even with a different reply for every choice.
-/
theorem unique {p : ℕ} (s : Finset ℕ) (a u v x y : ℕ → ℤ) (q K : ℤ) (j : ℕ)
    (nonneg : 0 ≤ q) (mem : j ∈ s) (bad : ¬q ∣ a j)
    (prior : ∀ i ∈ s, i < j → q ∣ a i)
    (binary : ∀ k, u k = v k ∨ |u k-v k| = 1)
    (hx : ∀ t, |x t| ≤ K) (hy : ∀ t, |y t| ≤ K)
    (room : ∀ t, 2*K*q + charge s a (u-v) t < (p:ℤ))
    (eq : ∀ t, ((q*(x t-y t) : ℤ) : ZMod p) = (conv s a (u-v) t : ZMod p)) :
    u = v := by
  by_contra h
  obtain ⟨k,w,b⟩ := first u v h binary
  have short (m : ℕ) : |(u-v) m| ≤ 1 := by
    simp only [Pi.sub_apply]
    rcases binary m with e|e
    · simp [e]
    exact e.le
  exact exclude s a (u-v) q K _ _ j k nonneg mem bad prior w b short
    (hx _) (hy _) (room _) (eq _)

end Akita.OrderedFilter
