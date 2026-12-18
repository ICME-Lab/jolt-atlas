import Akita.StripFrame
import Akita.CoarseAuthor
import Akita.CountRows

/-! I0697. Consecutive nearest residues of powers of two cannot
all reach the half-modulus bound. -/
namespace Akita.StripBits
open Finset StripStep
open SharedDivisor (low)
open RadiusCrossing (rn)

def mid (b t : ℤ) := t-b*rn t b
def step (b v : ℤ) (j : ℕ) := mid b (v*2^j)
def hi (b v : ℤ) (m : ℕ) := ∑ j ∈ range m, max (step b v j) 0
def lo (b v : ℤ) (m : ℕ) := ∑ j ∈ range m, min (step b v j) 0
def move (b v : ℤ) (m : ℕ) (x : ℤ) :=
  ∑ j ∈ range m, if x.toNat.testBit j then step b v j else 0

/--
id: F4937
from: [I0446, I0528, I0692, I0697, F3039, F3550, F4844, E04931]
keywords: [nearest residue, centered displacement, congruence class]

Each digit has an integer source step and can move the
direction by at most half a period.
-/
theorem centered (b v s : ℤ) (hb : 0 < b) :
    along b v s (mid b (v*s)) ∧ 2*|mid b (v*s)| ≤ b := by
  refine ⟨⟨-rn (v*s) b,by unfold mid; ring⟩,?_⟩
  have h := CoarseAuthor.half (v*s) b _ hb rfl
  rw [abs_mul,abs_of_pos (by decide : (0:ℤ)<2)] at h
  exact h

/--
id: F4938
from: [I0446, I0521, I0697, F3498, F4937, E04930, E04931]
keywords: [doubling, adjacent residues, nearest quotient, drift]

A large centered displacement forces the next one to be small.
This includes half ties without a parity restriction on b.
-/
theorem adjacent (b t : ℤ) (hb : 0 < b) :
    2*|mid b t|+|mid b (2*t)| ≤ b := by
  have half := (centered b t 1 hb).2
  rw [mul_one] at half
  have best (k : ℤ) : |mid b (2*t)| ≤ |2*t-b*k| :=
    sq_le_sq.mp (DiscreteRadius.best _ _ _ hb)
  rcases le_total 0 (mid b t) with p|n
  · rw [abs_of_nonneg p] at half ⊢
    have q := best (2*rn t b+1)
    rw [show 2*t-b*(2*rn t b+1)=2*mid b t-b by unfold mid; ring,
      abs_of_nonpos (show 2*mid b t-b ≤ 0 by omega)] at q
    omega
  · rw [abs_of_nonpos n] at half ⊢
    have q := best (2*rn t b-1)
    rw [show 2*t-b*(2*rn t b-1)=2*mid b t+b by unfold mid; ring,
      abs_of_nonneg (show 0 ≤ 2*mid b t+b by omega)] at q
    omega

/--
id: F4939
from: [I0697, F4938, E04930, E04931]
keywords: [binary alphabet, nearest residues, cumulative variation, telescoping]

Keeping the endpoint potential proves a one-third amortized
bound on the total span of the independent binary choices.
-/
theorem drift (b v : ℤ) (m : ℕ) (hb : 0 < b) :
    3*(hi b v m-lo b v m)+|step b v m| ≤ m*b+|mid b v| := by
  unfold hi lo
  induction m with
  | zero => simp [step]
  | succ m ih =>
    have a := adjacent b (v*2^m) hb
    rw [show 2*(v*2^m)=v*2^(m+1) by ring] at a
    change 2*|step b v m|+|step b v (m+1)| ≤ b at a
    rw [sum_range_succ,sum_range_succ,Nat.cast_succ,add_mul,one_mul]
    have gap : max (step b v m) 0 - min (step b v m) 0=|step b v m| := by
      rw [abs_eq_max_neg]; omega
    linarith only [gap,ih,a]

/--
id: F4940
from: [I0697, F4937, F4939, E04924, E04930, E04931]
keywords: [direction displacement, fifteen low bits, final stride, uniform six periods]

Include an independent final stride s with no doubling relation.
Six periods cover the full direction spread up to fifteen bits.
-/
theorem span (b v s : ℤ) (m : ℕ) (hb : 0 < b) (size : m ≤ 15) :
    hi b v m+max (mid b (v*s)) 0-(lo b v m+min (mid b (v*s)) 0) ≤ 6*b := by
  have gap : max (mid b (v*s)) 0 - min (mid b (v*s)) 0=|mid b (v*s)| := by
    rw [abs_eq_max_neg]; omega
  have h := (centered b v 1 hb).2
  rw [mul_one] at h
  have ma := mul_le_mul_of_nonneg_right (show (m:ℤ) ≤ 15 by omega) hb.le
  linarith only [gap,h,(centered b v s hb).2,ma,drift b v m hb,
    abs_nonneg (step b v m),hb]

/--
id: F4941
from: [I0167, I0257, I0697, F0897, F1664, F4937, E04919, E04931]
keywords: [direction coefficient, binary reconstruction, signed sum, exact direction class]

The fixed bits of the word suffice for every choice of the
multipliers. The full source is never multiplied by b here.
-/
theorem decode (b v x : ℤ) (m : ℕ) (hb : 0 < b) (cap : low (2^m) x) :
    along b v x (move b v m x) ∧ lo b v m ≤ move b v m x ∧ move b v m x ≤ hi b v m := by
  have nn := cap.1
  have lim : x.toNat < 2^m := by
    rw [← Int.ofNat_lt,Int.toNat_of_nonneg nn,Nat.cast_pow,Nat.cast_ofNat]
    exact cap.2
  have eq : (∑ j ∈ range m, if x.toNat.testBit j then (2:ℤ)^j else 0)=x := by
    have r := congrArg (fun z : ℕ => (z:ℤ)) (CountRows.decode m x.toNat lim)
    simpa [Multiplicities.mass,Int.toNat_of_nonneg nn] using r
  refine ⟨?_,sum_le_sum fun j _ => ?_,sum_le_sum fun j _ => ?_⟩
  · unfold along move
    conv => rhs; rhs; rhs; rw [← eq]
    rw [mul_sum,← sum_sub_distrib]
    apply dvd_sum
    intro j _
    split
    · exact (centered b v (2^j) hb).1
    · simp
  · split <;> simp
  · split <;> simp

end Akita.StripBits
