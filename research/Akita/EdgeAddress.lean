import Akita.HalfPacket

/-! I0715. Two unqualified residual ranges. Only the first and
last addresses change the predecessor, even on unused encodings. -/
namespace Akita.EdgeAddress
open SharedDivisor (low)
open UsefulStep OutwardPair KeepPrice
open RadiusCrossing (rn)

def band (d : ℤ) := 536805376≤d ∧ d≤1073610751
def box (u l : ℤ) := low 16384 u ∧ low 65536 l
def step (u : ℤ) := if u=0 then (-1:ℤ) else if u=16383 then 1 else 0
def high (u : ℤ) := u/8192
def offset (d u l : ℤ) := 65536*(u-1-step u)+(d-1073610752)*high u+l
def rem (d u l : ℤ) := offset d u l-d/2
def base (h u : ℤ) := h+8191+high u

/--
id: F5342
from: [I0695, I0713, I0715, E05106, E05116]
keywords: [upper bit, signed endpoint, 14-bit word, reference band]

Both functions have a simple bit description and the whole reference
interval lies inside the scale band.
-/
theorem bits (u : ℤ) :
    (low 16384 u → low 2 (high u) ∧ |step u|≤1) ∧
    (720995226≤u → u≤805224406 → band u) := by
  unfold low high step band
  rw [abs_le]
  split_ifs <;> omega

/--
id: F5343
from: [I0713, I0715, F5316, F5342, E05106, E05116]
keywords: [whole interval, signed edge cost, unconditional jump, upper code]

Every address decodes to an in-range residual and the full correction
is between −131072 and zero, without optimality or any score assumption.
-/
theorem safe (d u l : ℤ) (hd : band d) (w : box u l) :
    low d (offset d u l) ∧ |step u|≤1 ∧
    -131072≤step u*(2*rem d u l-d*step u) ∧ step u*(2*rem d u l-d*step u)≤0 := by
  have j := ((bits _).1 w.1).2
  unfold box low at w
  unfold band at hd
  have v : high u=0 ∨ high u=1 := by unfold high; omega
  refine ⟨?_,j,?_⟩
  · unfold low offset
    rcases v with e|e <;> rw [e] <;> unfold step high at * <;> split_ifs <;> omega
  · unfold rem offset
    rcases v with e|e <;> rw [e] <;> unfold step high at * <;> split_ifs <;> omega

/--
id: F5344
from: [I0713, I0715, F5318, F5323, F5342, E05106]
keywords: [ordinary half, payload, center, base translation]

Each half has an ordinary interval of length 8191 times 65536.
Where both halves cover zero residual either direction endpoint can be used.
-/
theorem ordinary (d h y : ℤ) (hd : band d) (hy : low d y) (hh : |h|≤8192)
    (inward : (h=8192 → y≤d/2) ∧ (h= -8192 → d/2≤y)) :
    ∃ u l, box u l ∧ low 16384 (base h u) ∧ step u=0 ∧ offset d u l=y := by
  unfold band at hd
  unfold low at hy
  rw [abs_le] at hh
  by_cases left : y≤d/2 ∧ h≠ -8192
  · let u := y/65536+1
    have e : high u=0 := by unfold high u; omega
    have j : step u=0 := by unfold step u; split_ifs <;> omega
    refine ⟨u,y%65536,?_⟩
    unfold box low base offset
    rw [e,j]
    unfold u
    omega
  · have r : d/2≤y ∧ h≠8192 := by omega
    let w := y-d+536805376
    have lo : 0≤w ∧ w<536805376 := by unfold w; omega
    let u := w/65536+8192
    have e : high u=1 := by unfold high u; omega
    have j : step u=0 := by unfold step u; split_ifs <;> omega
    refine ⟨u,w%65536,?_⟩
    unfold box low base offset
    rw [e,j]
    unfold u w
    omega

/--
id: F5345
from: [I0712, I0713, I0715, F5316, F5317, F5318, F5344, E05106, E05116]
keywords: [retained witness, exact residual, optional base, duplicate ends]

The two edge aliases cover every useful legal direction. The extra
base bound is only for the deterministic variant.
-/
theorem realize (x h k d : ℤ) (hd : band d) (n : rn x d=h)
    (inward : (h=8192 → unsigned x h d≤d/2) ∧ (h= -8192 → d/2≤unsigned x h d))
    (ok : legal 8192 h k) (g : 0≤cost x (d-1) k h) :
    ∃ u l, box u l ∧ low 16384 (base h u) ∧ k=h+step u ∧ x=d*h+rem d u l := by
  have lo := hd.1
  have hy := (interval _ _ _ (by omega : 0<d)).mp n
  have cap := ok.1
  rcases edge _ _ _ _ _ ok g with e|e|e
  · obtain ⟨u,l,w,b,j,m⟩ := ordinary _ _ _ hd hy cap inward
    refine ⟨u,l,w,b,by omega,?_⟩
    rw [rem,m]
    unfold unsigned
    omega
  · refine ⟨0,unsigned x h d,?_⟩
    unfold box low base rem offset step high
    norm_num
    unfold unsigned at *
    rw [abs_le] at cap
    omega
  · refine ⟨16383,unsigned x h d-d+65536,?_⟩
    unfold box low base rem offset step high
    norm_num
    unfold unsigned at *
    rw [abs_le] at cap
    omega

end Akita.EdgeAddress
