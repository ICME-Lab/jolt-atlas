import Akita.PowerLookup
import Akita.SplitGaps
import Akita.IntervalStride

/-! I0347. One low digit per row. The high digit, parity,
denominator powers and each shifted channel key are virtual. -/
namespace Akita.PowerRound
open SplitGaps SharedDivisor
noncomputable section
variable {F I : Type*} [Field F] {p W H h d : ℕ}

def bit (d : ℕ) := (d+1)%2

/--
id: F2422
from: [I0347, F1755, F2353, E02607, E02612]
keywords: [denominator parity, low digit, even radix, exact division]

Both parity and the half-denominator use just one nonlinear
column on the low digit, for any even radix.
-/
theorem parity (even : Even W) (h d : ℕ) :
    (combine W h d + 1)%2 = bit d ∧
    (combine W h d + 1)/2 = (d+1)/2+(W/2)*h := by
  have eq : combine W h d+1=d+1+2*((W/2)*h) := by
    unfold combine
    rw [← mul_assoc,show 2*(W/2)=W by have := Nat.even_iff.mp even; omega]
    ring
  rw [eq,Nat.add_mul_mod_self_left,Nat.add_mul_div_left _ _ (by decide)]
  exact ⟨rfl,rfl⟩

/--
id: F2423
from: [I0347, F2353, F2419, E02606, E02612]
keywords: [digit powers, private exponent, split denominator, geometric weight]

No exponentiation by a private large value is required at the
application terminal. The two functions use small public alphabets.
-/
theorem powers (r : F) (W h d : ℕ) :
    r^(combine W h d)=r^d*(r^W)^h := by
  rw [combine,pow_add,pow_mul]

def upper (W : ℕ) (z d : F) := (z-1-d)/(W:F)

/--
id: F2424
from: [I0347, F2353, E02612]
keywords: [honest denominator, virtual high digit, row word]

An honest denominator in the chosen band needs only its low
digit of Z minus one in the early row source.
-/
theorem encode (F : Type*) [Field F] (w : 0<W) (nz : (W:F)≠0)
    (z : ℕ) (lo : 0<z) (hi : z≤H*W) :
    ∃ d h : ℕ, d<W ∧ h<H ∧ combine W h d+1=z ∧ upper W (z:F) d=(h:F) := by
  obtain ⟨lt,r,e,_⟩ := split (H:=H) w (z-1)
  refine ⟨_,_,r,lt.mp (by omega),by omega,?_⟩
  have a := congrArg (fun n : ℕ => (n:F)) e
  simp only [combine,Nat.cast_add,Nat.cast_mul,Nat.cast_sub lo,Nat.cast_one] at a
  rw [upper,div_eq_iff nz]
  linear_combination -a

variable [CharP F p]

/--
id: F2425
from: [I0347, F2313, F2353, F2355, E02612]
keywords: [denominator binding, field quotient, bounded lift, radix membership]

With both digits authenticated, the virtual high key cannot
stand for a fractional quotient. No separate row denominator is needed.
-/
theorem row (nz : (W:F)≠0) (w : 0<W) (hd : d<W) (hh : h<H)
    (z : ℤ) (hz : 0<z) (small : z+(H:ℤ)*W ≤ (p:ℤ))
    (eq : upper W (z:F) d=h) : (combine W h d:ℤ)+1=z := by
  have e := SplitGaps.key (z:F) 1 0 W h d nz (by simpa [upper] using eq)
  have k := ((split (H:=H) w 0).2.2.2 d h hd hh).1
  have b : (combine W h d:ℤ)<(H:ℤ)*W := by exact_mod_cast k
  have g := DirectGaps.lift (F:=F) (p:=p) (a:=z) (b:=1) (d:=0)
    (x:=combine W h d) (by simpa only [Int.cast_one,Nat.cast_zero] using e)
    (by rw [abs_of_nonneg (by omega)]; omega)
  omega

def twice (n z o : F) (d : ℕ) := 2*n+(1-2*o)*z-(bit d:F)

/--
id: F2426
from: [I0347, F0648, F1755, F2313, E02607, E02612]
keywords: [integer rounding, single remainder, negative tie, field lift, channel]

A single comparison against Z minus one characterizes the
specified quotient in both directions under the common integer caps.
-/
theorem rounded (F : Type*) [Field F] [CharP F p] (large : 2^50≤p)
    (n z o : ℤ) (m d : ℕ) (bound : 0<z ∧ z≤2^22) (hn : |n|≤2^47) (ho : |o|≤2^23)
    (val : (m:ℤ)+1=z) (par : (m+1)%2=bit d) :
    o=(2*n+z)/(2*z) ↔ ∃ x : ℕ, x≤m ∧ (2:F)*x=twice (n:F) z o d := by
  have b : low 2 (bit d:ℤ) := by unfold low bit; omega
  have half : 2*(z/2)+(bit d:ℤ)=z := by omega
  rw [← IntervalStride.half n z o (z/2) (bit d) bound.1 half b]
  constructor
  · rintro ⟨u,v⟩
    let r := n+z/2-z*o
    have e : (r.toNat:ℤ)=r := Int.toNat_of_nonneg u
    refine ⟨r.toNat,by unfold r at *; omega,?_⟩
    have clean : 2*(r.toNat:ℤ)=2*n+(1-2*o)*z-bit d := by
      rw [e]
      unfold r
      linear_combination half
    have lift := congrArg (fun t : ℤ => (t:F)) clean
    unfold twice
    push_cast at lift
    exact lift
  · rintro ⟨x,hx,e⟩
    have zo : |z*o|≤(2:ℤ)^22*2^23 := by
      rw [abs_mul,abs_of_pos bound.1]
      exact mul_le_mul bound.2 ho (abs_nonneg _) (by decide)
    have a : ((2*n+z:ℤ):F)-((2*(z*o):ℤ):F)-(bit d:F)=((2*x:ℕ):F) := by
      push_cast
      unfold twice at e
      linear_combination -e
    have g := DirectGaps.lift (p:=p) a (by
      rw [abs_le] at hn zo
      unfold low at b
      rw [← lt_sub_iff_add_lt,← lt_sub_iff_add_lt,abs_lt]
      omega)
    unfold low
    omega

/--
id: F2427
from: [I0347, F2422, F2425, F2426, E02612]
keywords: [single digit, rounded channel, signed projection bounds, geometric inequality]

A bad output cannot satisfy the decoded comparison on both
authenticated row digits. The row bound is only needed for lifting.
-/
theorem exactKey (large : 2^50≤p) (even : Even W) (w : 0<W) (nz : (W:F)≠0)
    (hd : d<W) (hh : h<H) (size : H*W≤2^22)
    (n z o : ℤ) (bound : 0<z ∧ z≤2^22) (hn : |n|≤2^47) (ho : |o|≤2^23)
    (eq : upper W (z:F) d=h) :
    o=(2*n+z)/(2*z) ↔ ∃ x : ℕ, x≤combine W h d ∧ (2:F)*x=twice (n:F) z o d := by
  have v : (H:ℤ)*W≤2^22 := by exact_mod_cast size
  exact rounded F large n z o _ _ bound hn ho
    (row nz w hd hh z bound.1 (by omega) eq) (parity even h d).1

/--
id: F2428
from: [I0347, F1723, E02607, E02612]
keywords: [Q10, clipped, denominator, aligned half, exact capacity]

The two 1024-position denominator bounds factor into small
digit alphabets without a partially used upper window.
-/
theorem shapes : 127*1024=254*512 ∧ 4096*1024=2048*2048 ∧
    254*512≤2^22 ∧ 2048*2048≤2^22 ∧ 2^50≤2^64-59 := by decide +kernel

end
end Akita.PowerRound
