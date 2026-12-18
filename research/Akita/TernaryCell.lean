import Akita.LongerInterval
import Akita.SharpJump

/-! I0705. Two independent ordinary addresses, the same quotient
and one virtual low. All cells have the upward tie convention. -/
namespace Akita.TernaryCell
open LongerWord RadiusCrossing
open SharedDivisor (low)

def word := low 65536
def plan (d c r : ℤ) := image 65536 21844 3 3 c r d
def now (s : ℤ) := f 21844 3 s-10922
def prev (s : ℤ) := now s+g 21844 3 s-1
def tail (x h u d c r : ℤ) := x+d/2-d*h-c*f 21844 3 u-r*g 21844 3 u
def cell (x s u d c r : ℤ) := word s ∧ word u ∧ word (tail x (now s) u d c r)

/--
id: F5134
from: [I0703, I0705, F5107, E04997]
keywords: [ordinary address, full domain, corner, signed difference]

The exceptional address has a larger correction. It only enlarges
the set of existential witnesses one may test.
-/
theorem ranges (s : ℤ) (h : word s) :
    |now s|≤10922 ∧ -1≤prev s-now s ∧ prev s-now s≤2 ∧ |prev s|≤10924 := by
  have v := decode (m:=21844) (k:=3) (p:=3) (s:=s)
    (by decide) (by decide) (by decide) h
  unfold LongerBank.key low at v
  unfold prev now
  rw [abs_le,abs_le]
  omega

/--
id: F5135
from: [I0703, I0705, F5106, F5132, E04997]
keywords: [ternary correction, signed directions, address, affine inverse]

A single affine address encodes every ordinary pair.
-/
theorem pair (h k : ℤ) (hh : |h|≤10922) (jump : |k-h|≤1) :
    word (2*h+k+32767) ∧ now (2*h+k+32767)=h ∧ prev (2*h+k+32767)=k := by
  have key : LongerBank.key 21844 3 3 (h+10922) (k-h+1) := by
    unfold LongerBank.key low
    rw [abs_le] at hh jump
    omega
  obtain ⟨w,i,j⟩ := encode (by decide) (by decide) (by decide) key
  rw [show 2*h+k+32767=k-h+1+3*(h+10922) by ring]
  unfold prev now
  rw [i,j]
  exact ⟨w,by ring,by ring⟩

/--
id: F5136
from: [I0522, I0703, I0705, F3039, F3512, F5108, F5113, E04997]
keywords: [signed division, half-open residual, virtual low, overlapping strides]

The second word and the affine low enforce precisely the nearest-cell test.
-/
theorem rounding (x h d c r : ℤ) (hd : 0<d) (ok : plan d c r) :
    rn x d=h ↔ ∃ u, word u ∧ word (tail x h u d c r) := by
  change _ ↔ reach 65536 21844 3 3 c r (x+d/2-d*h)
  rw [ok _,nearest _ _ _ hd]
  unfold low
  omega

/--
id: F5137
from: [I0608, I0705, F5132, F5135, F5136, E04994, E04997, E05011]
keywords: [dense changes, pair of nearest codes, word coverage, integer normalization]

Each signed cell encodes both nearest codes whenever the jump fits.
-/
theorem witness (x a d H c r : ℤ) (ha : 0<a) (ad : a≤d)
    (small : |rn x d|≤H) (fits : H≤10922) (gap : (d-a)*(2*H+1)≤2*a)
    (ok : plan d c r) :
    ∃ s u, cell x s u d c r ∧ now s=rn x d ∧ prev s=rn x a := by
  have j := SharpJump.bound x a d H 1 ha ad small (by simpa using gap)
  obtain ⟨w,e,t⟩ := pair _ _ (small.trans fits) j
  obtain ⟨u,v,l⟩ := (rounding x _ d c r (ha.trans_le ad) ok).mp e.symm
  exact ⟨_,u,⟨w,v,l⟩,e,t⟩

/--
id: F5138
from: [I0657, I0703, I0704, I0705, F5106, F5122, F5135, F5136, E04997]
keywords: [single extra function, affine decoder, virtual low, joint read]

Two evaluations of one function suffice for both directions and
the virtual low, including at the extra address.
-/
theorem reads (x s u d c r : ℤ) :
    now s=f 21844 3 s-10922 ∧ prev s=s-32767-2*now s ∧
    tail x (now s) u d c r=x+d/2-d*now s+(3*r-c)*f 21844 3 u-r*u := by
  unfold tail prev now g
  exact ⟨rfl,by ring,by ring⟩

end Akita.TernaryCell
