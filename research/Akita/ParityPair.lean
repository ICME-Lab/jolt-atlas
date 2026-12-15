import Akita.PowerTerminal
import Akita.AnchorProduct

/-! I0356. A direct two-scalar competitor for rounded attention
using only one Boolean source per row and no per-channel word. -/
namespace Akita.ParityPair
open Finset Readback
variable {F J C : Type*} [Field F] {p M : ℕ}

/--
id: F2473
from: [I0356, F2313, E02634]
keywords: [bitness, scalar lookup, common alphabet, complement]

Two additional occurrences in the common table check a row
bit without a separate small product or an extracted range. -/
theorem guard [CharP F p] (lo : 2≤M) (hi : 2*M≤p) (e : F) :
    (∃ a b : ℕ, a<M ∧ b<M ∧ e=a ∧ 1-e=b) ↔ e=0 ∨ e=1 := by
  constructor
  · rintro ⟨a,b,ha,hb,h,r⟩
    have k : ((a+b:ℕ):F)=((1:ℕ):F) := by push_cast; linear_combination -h-r
    have u := CharP.natCast_injOn_Iio F p (show a+b<p by omega) (show 1<p by omega) k
    rcases show a=0 ∨ a=1 by omega with g|g <;> simp [h,g]
  · rintro (rfl|rfl)
    · exact ⟨0,1,by omega,by omega,by simp,by simp⟩
    · exact ⟨1,0,by omega,by omega,by simp,by simp⟩

def pair (M : ℕ) (e n z o : F) :=
  ∃ x y : ℕ, x<M ∧ y<M ∧ (x:F)+y+1=z ∧ 2*(x:F)+e=2*n+z-2*z*o

/--
id: F2474
from: [I0356, F0648, F1755, F2313, F2426, E02634]
keywords: [nearest division, negative ties, forced parity, field lift, one bit per row]

Every accepted channel forces the same true parity. Soundness
uses the original integer caps and does not require Z≤M. -/
theorem sound [CharP F p] (large : 2^50≤p) (size : M≤2^22)
    (n z o : ℤ) (hz : 0<z ∧ z≤2^22) (hn : |n|≤2^47) (ho : |o|≤2^23)
    (e : F) (b : e=0 ∨ e=1) (ok : pair M e n z o) :
    e=((z%2:ℤ):F) ∧ o=(2*n+z)/(2*z) := by
  obtain ⟨x,y,l,r,k,t⟩ := ok
  obtain ⟨u,hu,eu⟩ : ∃ u : ℕ, u<2 ∧ e=(u:F) := by
    rcases b with b|b
    · exact ⟨0,by decide,by simp [b]⟩
    · exact ⟨1,by decide,by simp [b]⟩
  have cap : ((z:F)-((0:ℤ):F)-(0:ℕ))=((x+y+1:ℕ):F) := by simp [← k]
  have s := DirectGaps.lift (p:=p) cap (by
    rw [sub_zero,abs_of_pos hz.1]
    omega)
  have a : ((2*n+z:ℤ):F)-((2*(z*o):ℤ):F)-(u:F)=((2*x:ℕ):F) := by
    push_cast
    rw [eu] at t
    linear_combination -t
  have zo : |z*o|≤(2:ℤ)^22*2^23 := by
    rw [abs_mul,abs_of_pos hz.1]
    exact mul_le_mul hz.2 ho (abs_nonneg _) (by decide)
  rw [abs_le] at hn zo
  have d := DirectGaps.lift (p:=p) a (by
    rw [← lt_sub_iff_add_lt,← lt_sub_iff_add_lt,abs_lt]
    omega)
  have q : (u:ℤ)=z%2 := by omega
  refine ⟨by rw [← q,Int.cast_natCast,eu],?_⟩
  rw [← IntervalStride.half n z o (z/2) u hz.1 (by omega) (by unfold SharedDivisor.low; omega)]
  unfold SharedDivisor.low
  omega

/--
id: F2475
from: [I0356, F1755, F2474, E02634]
keywords: [honest parity, range completeness, zero slack, denominator cap]

If the denominator is covered, one fixed parity choice works
for all its correct outputs regardless of the numerators. -/
theorem complete (F : Type*) [Field F] (n z o : ℤ) (hz : 0<z ∧ z≤M)
    (ok : o=(2*n+z)/(2*z)) :
    pair M ((z%2:ℤ):F) n z o := by
  have a := (IntervalStride.half n z o (z/2) (z%2) hz.1 (by omega)
    (by unfold SharedDivisor.low; omega)).mpr ok
  unfold SharedDivisor.low at a
  let x := (n+z/2-z*o).toNat
  let y := (z-1-x).toNat
  have l : (x:ℤ)=n+z/2-z*o := Int.toNat_of_nonneg a.1
  have r : (y:ℤ)=z-1-x := Int.toNat_of_nonneg (by omega)
  refine ⟨x,y,by omega,by omega,?_,?_⟩
  · exact_mod_cast congrArg (fun i : ℤ => (i:F)) (show (x:ℤ)+y+1=z by omega)
  · have t := congrArg (fun i : ℤ => (i:F))
      (show 2*(x:ℤ)+z%2=2*n+z-2*z*o by rw [mul_assoc 2 z o]; omega)
    push_cast at t
    exact t

/--
id: F2476
from: [I0356, F0648, F2474, E02634]
keywords: [unchecked bit, counterexample, shared denominator, integer rounding]

Without the Boolean constraint, the same wrong correction
could shift every output of a row by one. -/
theorem wrong (F : Type*) [Field F] :
    pair 2 (-2:F) 0 2 1 ∧ (1:ℤ)≠(2*0+2)/(2*2) := by
  exact ⟨⟨0,1,by decide,by decide,by push_cast; ring,by push_cast; ring⟩,by decide⟩

/--
id: F2477
from: [I0356, F0704, F2436, F2474, E02634]
keywords: [scalar projection, linear value, normalized channel mask, parity, no high source]

The earlier scalar slack projection survives with just a
constant correction and a linear read of the early parity bit. -/
theorem terminal [Fintype J] [Fintype C] (w : J → F) (v : J → C → F) (o : C → F)
    (a b e : F) (u : C → F) (unit : ∑ c, u c=1) :
    (∑ c, u c*(a*(Winner.lower w v o c-e)+b*(Winner.upper w v o c-(1-e)))) =
    (∑ j, w j*(2*(a-b)*(dot u (v j)-dot u o)+(a+b))) - (a-b)*e-2*b := by
  have k := Winner.slacks w v o a b u unit
  have s : (∑ c, u c*(a*(Winner.lower w v o c-e)+b*(Winner.upper w v o c-(1-e)))) =
      (∑ c, u c*(a*Winner.lower w v o c+b*Winner.upper w v o c)) -
      (∑ c, u c)*((a-b)*e+b) := by
    rw [sum_mul,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [s,k,unit]
  ring

end Akita.ParityPair
