import Akita.SharedDivisor
import Akita.ReadingClasses

/-! I0697. A residual selects a congruence class of directions.
Work over integers throughout, including the choice of a translate. -/
namespace Akita.StripStep
open SharedDivisor (low)

def along (b v y h : ℤ) := b ∣ h-v*y
def anchor (b r t : ℤ) := t-(t-r)%b
def path (b K z h : ℤ) := ∃ k, low K k ∧ h=z+b*k

/--
id: F4921
from: [I0268, I0661, I0697, F1752, F4524, E04919, E04927]
keywords: [residual congruence, unit source coefficient, direction progression, Bezout identity]

A negative inverse identifies exactly which directions pair with
a given residual to give an integer source.
-/
theorem integral (a b v y h : ℤ) (unit : b ∣ 1+a*v) :
    b ∣ y+a*h ↔ along b v y h := by
  obtain ⟨w,u⟩ := unit
  constructor
  · rintro ⟨t,d⟩
    refine ⟨w*h-v*t,?_⟩
    linear_combination h*u-v*d
  · rintro ⟨t,d⟩
    refine ⟨w*y+a*t,?_⟩
    linear_combination y*u+a*d

/--
id: F4922
from: [I0268, I0661, I0697, F4524, F4921, E04919]
keywords: [coprime coefficients, Bezout identity, residual steps, negative inverse]

The required multiplier exists for every reduced representative,
including denominator one.
-/
theorem inverse (a b : ℤ) (cop : Int.gcd a b=1) : ∃ v : ℤ, b ∣ 1+a*v := by
  refine ⟨-Int.gcdA a b,Int.gcdB a b,?_⟩
  have u := Int.gcd_eq_gcd_ab a b
  rw [cop,Nat.cast_one] at u
  linarith only [u]

/--
id: F4923
from: [I0661, I0697, F4524, E04919, E04923]
keywords: [translated remainder, greatest representative, arithmetic progression]

Take the unique representative in the b consecutive positions
ending at a prescribed upper bound.
-/
theorem atMost (b r t : ℤ) (hb : 0 < b) :
    b ∣ anchor b r t-r ∧ t-b < anchor b r t ∧ anchor b r t ≤ t := by
  unfold anchor
  refine ⟨⟨(t-r)/b,by rw [Int.emod_def]; ring⟩,?_⟩
  have := Int.emod_nonneg (t-r) hb.ne'
  have := Int.emod_lt_of_pos (t-r) hb
  omega

/--
id: F4924
from: [I0268, I0697, F1737, F4923, E04919]
keywords: [progression coverage, bounded index, congruence class, interval guard]

Two strict comparisons against the unused adjacent points
suffice for coverage, even when z is negative.
-/
theorem onPath (b K z h v y : ℤ) (hb : 0 < b)
    (hz : along b v y z) (hh : along b v y h)
    (lo : z-b<h) (hi : h<z+b*K) : path b K z h := by
  have d : b ∣ h-z := by
    simpa only [sub_sub_sub_cancel_right] using dvd_sub hh hz
  obtain ⟨k,eq⟩ := d
  refine ⟨k,⟨?_,?_⟩,by omega⟩
  · by_contra! bad
    have := mul_le_mul_of_nonneg_left (show k ≤ -1 by omega) hb.le
    linarith only [this,eq,lo]
  · exact lt_of_mul_lt_mul_left (by omega : b*k < b*K) hb.le

/--
id: F4925
from: [I0268, I0697, F1737, F4924, E04919, E04923]
keywords: [progression span, positive stride, terminal displacement]

Every encoded direction lies between the two ends of its path.
-/
theorem limits (b K z h : ℤ) (hb : 0 < b) (hit : path b K z h) :
    z ≤ h ∧ h ≤ z+b*K-b := by
  obtain ⟨k,⟨lo,hi⟩,rfl⟩ := hit
  have := mul_nonneg hb.le lo
  have top := mul_le_mul_of_nonneg_left (show k ≤ K-1 by omega) hb.le
  constructor <;> linarith

/--
id: F4926
from: [I0268, I0697, F4924, E04919]
keywords: [compensating stride, direction residue, arithmetic progression]

The compensation digit preserves the required class.
-/
theorem preserve (b K z h v y : ℤ) (hz : along b v y z) (hit : path b K z h) :
    along b v y h := by
  obtain ⟨k,_,rfl⟩ := hit
  unfold along
  rw [add_sub_right_comm]
  exact dvd_add hz (dvd_mul_right _ _)

/--
id: F4927
from: [I0268, I0697, F4923, F4924, F4925, F4926, E04919, E04924, E04925]
keywords: [direction spread, compensation budget, common translation, full coverage]

A single translate works over an entire interval of displacements.
Its value depends on the first ordinate and the right displacement
bound, and only the spread enters the capacity condition.
-/
theorem spread (b K v H L U y d r : ℤ) (hb : 0 < b) (nh : 0 ≤ H)
    (room : 2*H+1+(U-L) ≤ b*K)
    (bd : L ≤ d ∧ d ≤ U) (rep : along b v r d) :
    let z := anchor b (v*y) (b-1-H-U)+d
    along b v (y+r) z ∧
    (∀ h, |h| ≤ H → along b v (y+r) h → path b K z h) ∧
    (∀ h, path b K z h → |h| ≤ b*K) := by
  intro z
  obtain ⟨ok,l,u⟩ := atMost b (v*y) (b-1-H-U) hb
  have yes : along b v (y+r) z := by
    unfold along z
    rw [mul_add,add_sub_add_comm]
    exact dvd_add ok rep
  refine ⟨yes,?_,?_⟩
  · intro h cap fit
    rw [abs_le] at cap
    apply onPath _ _ _ _ _ _ hb yes fit <;> unfold z <;> omega
  · intro h fit
    have := limits b K z h hb fit
    rw [abs_le]
    unfold z at *
    omega

end Akita.StripStep
