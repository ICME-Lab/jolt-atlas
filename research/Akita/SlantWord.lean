import Akita.JointWindow

/-! I0708. A signed spill and a single fixed function of a 16-bit word. -/
namespace Akita.SlantWord
open TernaryCell CeilingEnergy JointWindow
open SharedDivisor (low)

def address (m t : ℤ) := 32768+17*(m-1810)+15*t
def digit (s : ℤ) := (8*(s-32768)+8)%17-8
def index (s : ℤ) := 1810+(s-32768-15*digit s)/17
def diff (s : ℤ) := 4352*(s-32768)
def left (m t : ℤ) := 36992*m+65280*max t 0
def right (m t : ℤ) := 36992*(3620-m)+65280*max (-t) 0
def table (s : ℤ) :=
  if 0 ≤ index s ∧ index s≤3620 then left (index s) (digit s) else max (diff s) 0
def first (s v : ℤ) := table s+v
def second (s w : ℤ) := table s-diff s+w

/--
id: F5185
from: [I0525, I0703, I0708, E05023, E05024]
keywords: [balanced digit, odd modulus, inverse address, signed spill]

The two affine address components are exactly recoverable on the
intended rectangle. The signed digit always lies in its short range.
-/
theorem inverse (m t : ℤ) (hm : 0≤m ∧ m≤3620) (ht : -8≤t ∧ t≤8) :
    word (address m t) ∧ digit (address m t)=t ∧ index (address m t)=m := by
  have k : digit (address m t)=t := by
    have eq : 8*(address m t-32768)+8=t+8+(8*(m-1810)+7*t)*17 := by
      unfold address
      ring
    unfold digit
    rw [eq,Int.add_mul_emod_self_right,Int.emod_eq_of_lt (by omega) (by omega)]
    omega
  refine ⟨?_,k,?_⟩
  · unfold word low address
    omega
  · unfold index
    rw [k]
    unfold address
    omega

/--
id: F5186
from: [I0708, F5185, E05024]
keywords: [single fixed function, affine difference, two outputs, shared coarse address]

The second base needs only the first base and the raw address.
-/
theorem bases (m t : ℤ) (hm : 0≤m ∧ m≤3620) (ht : -8≤t ∧ t≤8) :
    word (address m t) ∧ table (address m t)=left m t ∧
    table (address m t)-diff (address m t)=right m t := by
  obtain ⟨s,u,v⟩ := inverse m t hm ht
  unfold table
  rw [u,v,if_pos hm]
  refine ⟨s,rfl,?_⟩
  unfold left right diff address
  omega

/--
id: F5187
from: [I0706, I0708, F5165, E05024]
keywords: [padding safety, total decoder, independent low words, two score ranges]

Every triple is safe even when the coarse address is padding.
There is no circuit obligation to test for a used address.
-/
theorem safe (s v w : ℤ) (hs : word s) (hv : word v) (hw : word w) :
    low W (first s v) ∧ low W (second s w) := by
  have r : -8≤digit s ∧ digit s≤8 := by unfold digit; omega
  have d : address (index s) (digit s)=s := by
    have a : (s-32768-15*digit s)%17=0 := by unfold digit; omega
    unfold address index
    omega
  unfold word low at hs hv hw
  unfold first second table low W
  split
  · unfold left diff
    unfold address at d
    omega
  · unfold diff
    omega

end Akita.SlantWord
