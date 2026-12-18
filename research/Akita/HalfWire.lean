import Akita.HalfAddress
import Akita.Carrier

/-! I0713. Recover the short base as a virtual address over the
proof field. The divisor is public and the same for a whole row. -/
namespace Akita.HalfWire
open HalfAddress UsefulStep
open RoundTie (P)
open RadiusCrossing (rn)
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def bias (d u l : ℤ) :=
  -8191*d+49152*u-805306368*(1+flag u)+l-8192-8192*flag l-d/2

def virtual (x d u l : ℤ) : ZMod P :=
  ((x : ZMod P)-(bias d u l : ZMod P))/(d : ZMod P)

def visible (x d b u l : ℤ) := box b u l ∧ virtual x d u l=(b : ZMod P)

/--
id: F5325
from: [I0704, I0713, F5138, F5319, E05102, E05104]
keywords: [affine read, virtual base, flag cancellation, source identity]

After collecting coefficients the two flag multiples are independent
of d. Only a public affine bias and one scaling remain.
-/
theorem collect (d b u l : ℤ) : source d b u l=d*b+bias d u l := by
  unfold source now offset start localPos bias
  ring

/--
id: F5326
from: [I0659, I0713, F0049, F4510, F5325, E05104]
keywords: [divisor inverse, virtual address, proof modulus, scaled read]

The public scaling is defined throughout the band and agrees with
a direct modular source check.
-/
theorem recover (x d b u l : ℤ) (hd : band d) :
    virtual x d u l=(b : ZMod P) ↔ (x : ZMod P)=(source d b u l : ZMod P) := by
  have nz : (d : ZMod P)≠0 := by
    intro eq
    have e : d=0 := by
      apply CenteredLift.distance _ _ 1 0 (by decide) (by simpa using eq : (d : ZMod P)=(↑(0:ℤ) : ZMod P))
      unfold band at hd
      norm_num [P]
      rw [abs_of_pos (by omega : 0<d)]
      omega
    have := hd.1
    omega
  rw [virtual,div_eq_iff nz,collect,Int.cast_add,Int.cast_mul,sub_eq_iff_eq_add,mul_comm (b : ZMod P)]

/--
id: F5327
from: [I0659, I0706, I0713, F3039, F4510, F5160, F5321, F5326, E05105]
keywords: [modular recovery, virtual range, source lift, coupled direction]

All 44-bit cells lift independently of the sign checks, with the original
external signed source bound. The base has no independent field choice.
-/
theorem lift (x d b u l : ℤ) (hd : band d) (bound : |x|≤2^62) :
    visible x d b u l ↔ box b u l ∧ source d b u l=x := by
  unfold visible
  rw [recover _ _ _ _ _ hd]
  refine ⟨?_,fun ⟨a,e⟩ => ⟨a,by rw [e]⟩⟩
  rintro ⟨a,e⟩
  have pos : 0<d := by have := hd.1; omega
  obtain ⟨bnd,_,_,n⟩ := safe _ _ _ _ hd a
  have near := (RadiusCrossing.nearest _ _ _ pos).mp n
  rw [abs_le] at bnd
  have hi := hd.2
  have lim : |source d b u l|≤2^44 := by
    rw [abs_le]
    constructor <;> linarith only [near.1,near.2,hi,
      mul_le_mul_of_nonneg_left bnd.1 pos.le,mul_le_mul_of_nonneg_left bnd.2 pos.le]
  refine ⟨a,Eq.symm ?_⟩
  apply CenteredLift.distance _ _ 1 0 (by decide) e
  norm_num [P]
  omega

/--
id: F5328
from: [I0713, F5321, F5327, E05105]
keywords: [raw directions, jump cap, output radius, virtual base]

The three range tests alone imply rounding and the two bounds needed
by the score argument, including for unused addresses.
-/
theorem decode (x d b u l : ℤ) (hd : band d) (bound : |x|≤2^62)
    (ok : visible x d b u l) :
    rn x d=now b u ∧ |now b u|≤8192 ∧ |prev b u l-now b u|≤1 := by
  obtain ⟨a,e⟩ := (lift _ _ _ _ _ hd bound).mp ok
  obtain ⟨f,g,_,n⟩ := safe _ _ _ _ hd a
  exact ⟨e ▸ n,f,g⟩

end
end Akita.HalfWire
