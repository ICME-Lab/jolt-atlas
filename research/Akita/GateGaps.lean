import Mathlib.Data.Nat.Size
import Mathlib.Data.Int.Basic

/-! I0622. Signed order with a deleted interval, followed by
little-endian bit planes. The first predecessor is -1. -/
namespace Akita.GateGaps

def eligible (c x : ℤ) := -1073741824 ≤ x ∧ x ≤ 1073741824 ∧ (x < -c ∨ c ≤ x)
def rank (c x : ℤ) := x+1073741824-(if c ≤ x then 2*c else 0)
def value (c r : ℤ) := r-1073741824+(if 1073741824-c ≤ r then 2*c else 0)

/--
id: F4247
from: [I0622, E04446]
keywords: [signed gate, rank map, deleted interval, order preservation]

Both signs map to disjoint adjacent rank intervals. The positive endpoint
is inclusive and the negative end of the deleted interval is excluded.
-/
theorem ranked (c x y : ℤ) (hc : 0 < c) (hx : eligible c x) (hy : eligible c y) :
    0 ≤ rank c x ∧ rank c x ≤ 2147483648-2*c ∧ value c (rank c x) = x ∧
    (rank c x < rank c y ↔ x < y) := by
  unfold eligible at *
  unfold value rank
  split_ifs <;> omega

/--
id: F4248
from: [I0622]
keywords: [signed gate, inverse rank, canonical encoding, checked addition]

Every accepted increment gives a unique valid value with a strictly
greater rank, even at the core boundary or for a zero gap.
-/
theorem restore (c p g : ℤ) (hc : 0 < c) (hp : -1 ≤ p) (hg : 0 ≤ g)
    (limit : p+1+g ≤ 2147483648-2*c) :
    let r := p+1+g
    eligible c (value c r) ∧ rank c (value c r) = r ∧ p < r ∧ r-p-1 = g := by
  dsimp
  unfold eligible rank value
  split_ifs <;> omega

/--
id: F4249
from: [I0622, F4247]
keywords: [rank gap, word bound, first predecessor, warp capacity]

Differences minus one fit in 31 bits including the initial jump.
-/
theorem delta (c x p : ℤ) (hc : 0 < c) (hx : eligible c x)
    (hp : -1 ≤ p) (h : p < rank c x) :
    let g := rank c x-p-1
    0 ≤ g ∧ g < 2147483648 ∧ value c (p+1+g) = x := by
  obtain ⟨_,ub,inv,_⟩ := ranked c x x hc hx hx
  dsimp
  rw [show p+1+(rank c x-p-1) = rank c x by omega,inv]
  omega

def word (b : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | n+1 => 2 * word (fun j => b (j+1)) n + (b 0).toNat

/--
id: F4250
from: [I0622]
keywords: [little endian, ballot, bit plane, word reconstruction]

A ballot is a bounded unsigned word including when its top bit is set.
-/
theorem bits (b : ℕ → Bool) (n : ℕ) :
    word b n < 2^n ∧ ∀ i < n, (word b n).testBit i = b i := by
  induction n generalizing b with
  | zero => simp [word]
  | succ n ih =>
    let c := fun j => b (j+1)
    obtain ⟨h,k⟩ := ih c
    have t : (b 0).toNat ≤ 1 := by cases b 0 <;> decide
    change 2*word c n + (b 0).toNat < 2^(n+1) ∧ _
    constructor
    · rw [Nat.pow_succ]
      omega
    intro i hi
    change (2*word c n + (b 0).toNat).testBit i = _
    cases i with
    | zero =>
      rw [Nat.testBit_zero]
      cases e : b 0
      · simp only [Bool.toNat_false, decide_eq_false_iff_not]
        omega
      · simp only [Bool.toNat_true, decide_eq_true_eq]
        omega
    | succ i =>
      rw [Nat.testBit_succ,show (2*word c n+(b 0).toNat)/2=word c n by omega]
      exact k i (by omega)

/--
id: F4251
from: [I0622, F4250]
keywords: [bit transposition, warp ballot, exact decoding, zero width]

Decode each word from its column in the little-endian ballot matrix.
The same identity with the dimensions exchanged recovers the ballots.
-/
theorem transpose (x : ℕ → ℕ) (lanes width i : ℕ)
    (hi : i < lanes) (bound : x i < 2^width) :
    word (fun j => (word (fun k => (x k).testBit j) lanes).testBit i) width = x i := by
  obtain ⟨ub,h⟩ := bits (fun j => (word (fun k => (x k).testBit j) lanes).testBit i) width
  apply Nat.eq_of_testBit_eq
  intro j
  by_cases hj : j < width
  · rw [h j hj]
    exact (bits (fun k => (x k).testBit j) lanes).2 i hi
  · have le : 2^width ≤ (2:ℕ)^j := Nat.pow_le_pow_right (by decide) (by omega)
    rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le ub le),
        Nat.testBit_lt_two_pow (lt_of_lt_of_le bound le)]

/--
id: F4252
from: [I0622, F4250]
keywords: [minimal width, canonical top plane, packed gate, word bound]

A nonzero final ballot rules out every smaller width. Width zero
is already minimal. Each complete group saves at least three bytes.
-/
theorem minimal (x : ℕ → ℕ) (w : ℕ) (fit : ∀ i < 32, x i < 2^31)
    (top : w ≠ 0 → word (fun k => (x k).testBit (w-1)) 32 ≠ 0) :
    (∀ b : ℕ, (∀ i < 32, x i < 2^b) → w ≤ b) ∧ 1+4*w ≤ 125 := by
  have h : ∀ b : ℕ, (∀ i < 32, x i < 2^b) → w ≤ b := by
    intro b hb
    by_contra bad
    apply top (by omega)
    obtain ⟨ub,k⟩ := bits (fun j => (x j).testBit (w-1)) 32
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.zero_testBit]
    by_cases hi : i < 32
    · rw [k i hi]
      exact Nat.testBit_lt_two_pow (lt_of_lt_of_le (hb i hi)
        (Nat.pow_le_pow_right (by decide) (by omega)))
    exact Nat.testBit_lt_two_pow (lt_of_lt_of_le ub
      (Nat.pow_le_pow_right (by decide) (by omega)))
  exact ⟨h, by have := h 31 fit; omega⟩

end Akita.GateGaps
