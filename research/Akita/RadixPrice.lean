import Akita.StripBits

/-! I0700. A positional block of length j starting at residue
bit i has a displacement spread of (2^j-1) times the least
absolute displacement for one such digit. -/
namespace Akita.RadixPrice
open StripBits RadiusCrossing

def cost (b v : ℤ) (i j : ℕ) := ((2:ℤ)^j-1)*|step b v i|
def price (b v : ℤ) (i : ℕ) : List ℕ → ℤ
  | [] => 0
  | j::xs => cost b v i j + price b v (i+j) xs
def wide : List ℕ → ℕ
  | [] => 0
  | j::xs => (if j=1 then 0 else 1)+wide xs

/--
id: F5011
from: [I0283, I0697, I0700, F1930, F3498, F4937, E04959, E04964]
keywords: [residue price, arbitrary representative, centered minimum, block digit]

The least absolute choice minimizes the spread contributed by
each independent positional digit, even when the step is signed.
-/
theorem cheapest (b v d : ℤ) (i j : ℕ) (hb : 0<b)
    (h : StripStep.along b v (2^i) d) :
    cost b v i j ≤ ((2:ℤ)^j-1)*|d| := by
  obtain ⟨k,hk⟩ := h
  have t : |step b v i| ≤ |v*2^i-b*(-k)| :=
    sq_le_sq.mp (DiscreteRadius.best _ _ _ hb)
  rw [show v*2^i-b*(-k)=d by linarith only [hk]] at t
  exact mul_le_mul_of_nonneg_left t (sub_nonneg.mpr (one_le_pow₀ (by decide)))

/--
id: F5012
from: [I0283, I0697, I0700, F1930, F4937, E04964]
keywords: [near rational, modular separation, integer step, nonzero multiple]

When A v is close to a multiple B of b, a stride whose B-fold
multiple misses divisibility by A still consumes a full period
after accounting for the approximation error.
-/
theorem gap (b v t A B r : ℤ) (hb : 0<b) (eq : A*v=b*B+r)
    (miss : ¬A ∣ B*t) :
    b-|r*t| ≤ |A| * |mid b (v*t)| := by
  have nz : B*t-A*rn (v*t) b ≠ 0 := fun h => miss ⟨_,sub_eq_zero.mp h⟩
  have l := mul_le_mul_of_nonneg_left (Int.one_le_abs nz) hb.le
  rw [mul_one] at l
  have id : b*(B*t-A*rn (v*t) b)=A*mid b (v*t)-r*t := by
    unfold mid
    linear_combination -t*eq
  have c : b≤|b*(B*t-A*rn (v*t) b)| := by rw [abs_mul,abs_of_pos hb]; exact l
  rw [id] at c
  have bound := c.trans (abs_sub _ _)
  rw [abs_mul] at bound
  exact sub_le_iff_le_add.mpr bound

/--
id: F5013
from: [I0697, I0700, F4939, E04959, E04964, E04965]
keywords: [telescoping lower bound, mixed radix, potential, fixed functions]

A local affine price plus a change of potential certifies
every order of every digit partition simultaneously.
-/
theorem telescope (b v scale A B C : ℤ) (P : ℕ → ℤ)
    (h : ∀ i j : ℕ, A*j+B+C*(if j=1 then 0 else 1)+P (i+j)-P i ≤ scale*cost b v i j)
    (i : ℕ) (xs : List ℕ) :
    A*xs.sum+B*xs.length+C*wide xs+P (i+xs.sum)-P i ≤ scale*price b v i xs := by
  induction xs generalizing i with
  | nil => simp [wide,price]
  | cons j xs ih =>
    simp only [List.sum_cons,List.length_cons,wide,price,Nat.cast_add,Nat.cast_one,
      Nat.cast_ite,Nat.cast_zero,← Nat.add_assoc]
    linarith only [h i j,ih (i+j)]

/--
id: F5014
from: [I0697, I0700, F5012, E04964]
keywords: [one third, odd factor, dyadic step, telescoping loss]

A near-third inverse loses at most the increment of a single
power-of-two potential per block, regardless of its length.
-/
theorem third (b v : ℤ) (hb : 0<b) (eq : 3*v=b-1) (i j : ℕ) :
    b*((2:ℤ)^j-1)-(2^(i+j)-2^i) ≤ 3*cost b v i j := by
  have miss : ¬(3:ℤ) ∣ 1*2^i := by
    rw [one_mul]
    have prime : Prime (3:ℤ) := by norm_num
    exact fun bad => (by decide : ¬(3:ℤ) ∣ 2) (prime.dvd_of_dvd_pow bad)
  have g := gap b v (2^i) 3 1 (-1) hb (by omega) miss
  simp only [neg_one_mul,abs_neg,abs_of_pos (show (0:ℤ)<2^i by positivity),
    abs_of_pos (show (0:ℤ)<3 by decide)] at g
  have t := mul_le_mul_of_nonneg_left g
    (sub_nonneg.mpr (show (1:ℤ) ≤ 2^j from one_le_pow₀ (by decide)))
  unfold cost step
  rw [pow_add]
  linarith only [t]

end Akita.RadixPrice
