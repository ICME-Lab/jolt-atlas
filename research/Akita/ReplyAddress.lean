import Akita.EdgeTrial

/-! I0714, I0716. The two support alphabets use only residual tables. -/
namespace Akita.ReplyAddress
open EdgeAddress
open SharedDivisor (low)

abbrev K : ℤ := 67108863
abbrev L : ℤ := 33554431
def hi (u : ℤ) := u-8191*high u
def digit (u : ℤ) := u-step u-1
def narrow (u : ℤ) := hi u-step u-1
def direct (a b : ℤ) := 16382*hi a+digit b-K
def cross (a b : ℤ) := 8191*hi a+narrow b-L

/--
id: F5379
from: [I0714, I0715, I0716, F5342, F5343, E05137]
keywords: [existing flags, short reply, mixed radix, unconditional ranges]

All three affine reads of the original two table functions have
the required intervals on every 14-bit address.
-/
theorem ranges (u : ℤ) (h : low 16384 u) :
    low 8193 (hi u) ∧ low 16382 (digit u) ∧ low 8191 (narrow u) := by
  unfold low at *
  unfold narrow hi digit high step
  split_ifs <;> omega

/--
id: F5380
from: [I0714, I0716, F5347, F5379, E05137]
keywords: [pair validity, short response, signed range, extraction factor]

Every pair is safe for both the two-answer and four-answer tests.
-/
theorem safe (a b : ℤ) (x : low 16384 a) (y : low 16384 b) :
    |direct a b|≤K ∧ |cross a b|≤L ∧ 2*K≤134217726 ∧ 4*L≤134217726 := by
  have t := (ranges _ x).1
  have s := (ranges _ y).2
  unfold low at t s
  unfold direct cross K L
  rw [abs_le,abs_le]
  omega

/--
id: F5381
from: [I0714, I0716, F5379, E05137]
keywords: [large digit, right inverse, half flag, endpoint overlap]

The high digit maps onto an interval with one more than 8192 entries.
-/
theorem onto (a : ℤ) (h : low 8193 a) : ∃ u, low 16384 u ∧ hi u=a := by
  unfold low at h
  by_cases e : a=8192
  · exact ⟨16383,by unfold low; decide,by rw [e]; decide⟩
  exact ⟨a,by unfold low; omega,by unfold hi high; omega⟩

/--
id: F5382
from: [I0714, I0716, F5379, F5381, E05132, E05137]
keywords: [all binary answers, asymmetric endpoint, 511 rows, two words]

The direct interval has one asymmetric endpoint and includes all
honest centered replies for 511 rows.
-/
theorem encode (z : ℤ) (b : -K≤z) (t : z<K) :
    ∃ a u, low 16384 a ∧ low 16384 u ∧ direct a u=z := by
  unfold K at b t
  obtain ⟨a,x,e⟩ := onto ((z+67108863)/16382) (by unfold low; omega)
  refine ⟨a,(z+67108863)%16382+1,x,by unfold low; omega,?_⟩
  rw [direct,e]
  unfold digit step K
  split_ifs <;> omega

/--
id: F5383
from: [I0714, I0716, F5379, F5381, E05126, E05137]
keywords: [four corners, honest reply, exact signed interval]

The four-answer interval is symmetric with every value available.
-/
theorem encodeCross (z : ℤ) (h : |z|≤L) :
    ∃ a u, low 16384 a ∧ low 16384 u ∧ cross a u=z := by
  unfold L at h
  rw [abs_le] at h
  obtain ⟨a,x,e⟩ := onto ((z+33554431)/8191) (by unfold low; omega)
  refine ⟨a,(z+33554431)%8191+1,x,by unfold low; omega,?_⟩
  rw [cross,e]
  unfold narrow hi high step L
  split_ifs <;> omega

end Akita.ReplyAddress
