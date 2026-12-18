import Akita.CenteredRatio

/-! I0695. A clipped translate of the ordinary lookup window covers
the entire feasible part of that window in any sufficiently wide cell. -/
namespace Akita.ShiftCell

def ceilDiv (a d : ℤ) := (a-1)/d+1

def inside (s L l : ℤ) := s ≤ l ∧ l < s+L

def start (s L a z d : ℤ) :=
  max (ceilDiv a d) (min s (ceilDiv z d-L))

/--
id: F4875
from: [I0509, I0695, F3432, E04900]
keywords: [signed ceiling, Euclidean division, lower endpoint]

The first admissible integer uses the same division for both
signs of the threshold.
-/
theorem ceil_le (a d l : ℤ) (hd : 0 < d) : ceilDiv a d ≤ l ↔ a ≤ d*l := by
  unfold ceilDiv
  have eq : (a-1)/d < l ↔ a-1 < l*d := Int.ediv_lt_iff_lt_mul hd
  rw [mul_comm l d] at eq
  omega

/--
id: F4876
from: [I0509, I0695, F4875, E04900]
keywords: [integer interval, open upper endpoint, signed cell]

Both the inclusive start and the exclusive stop use the ceiling.
-/
theorem interval (a z d l : ℤ) (hd : 0 < d) :
    (a ≤ d*l ∧ d*l < z) ↔ (ceilDiv a d ≤ l ∧ l < ceilDiv z d) := by
  have := ceil_le z d l hd
  rw [← ceil_le a d l hd]
  omega

/--
id: F4877
from: [I0695, F4875, E04900]
keywords: [integer floor, common stride, whole window, sufficient length]

Distance dL between thresholds suffices to retain L consecutive
integers, without any divisibility hypothesis.
-/
theorem length (a z d L : ℤ) (hd : 0 < d) (wide : d*L ≤ z-a) :
    ceilDiv a d+L ≤ ceilDiv z d := by
  have h := (ceil_le z d (ceilDiv z d) hd).mp le_rfl
  have t := (ceil_le a d (ceilDiv z d-L) hd).mpr (by linarith only [h,wide])
  omega

/--
id: F4878
from: [I0268, I0509, I0695, F3432, F4876, F4877, E04900]
keywords: [fixed width, translated interval, half-open cell, range soundness]

Every key passing the translated test satisfies the original cell.
It need not be in the original key interval.
-/
theorem sound (s L a z d l : ℤ) (hd : 0 < d) (wide : d*L ≤ z-a)
    (key : inside (start s L a z d) L l) :
    a ≤ d*l ∧ d*l < z := by
  rw [interval _ _ _ _ hd]
  have := length a z d L hd wide
  unfold inside start at key
  omega

/--
id: F4879
from: [I0268, I0509, I0695, F4876, E04900]
keywords: [range completeness, displaced start, intersection cover, nonempty overlap]

Every member of the old interval passing the cell survives.
Its existence also bounds the displacement independently of d.
-/
theorem complete (s L a z d l : ℤ) (hd : 0 < d) (old : inside s L l)
    (cell : a ≤ d*l ∧ d*l < z) :
    |start s L a z d-s| < L ∧ inside (start s L a z d) L l := by
  rw [interval _ _ _ _ hd] at cell
  unfold inside at *
  unfold start
  rw [abs_lt]
  omega

/--
id: F4880
from: [I0691, I0693, I0695, F4879, E04890, E04900]
keywords: [low envelope, exceptional position, signed lift, centered key]

The verifier can check the displacement using only public
parameters. Every accepted low then has a uniform bound.
-/
theorem radius (V s l : ℤ) (move : |s-(-V)| < 2*V) (key : inside s (2*V) l) :
    |l| < 3*V := by
  rw [abs_lt] at move ⊢
  unfold inside at key
  omega

end Akita.ShiftCell
