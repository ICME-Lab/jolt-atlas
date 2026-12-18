import Akita.RadixLayout
import Akita.InnerTie
import Akita.StripPacket

/-! I0700. The near-third inverse occurs at a genuine integer
normalization row, including the denominator and order tests. -/
namespace Akita.RadixWitness
open InnerTie (pair)
open RatioDirection (cert num den)
open RadixBarrier RadixLayout

abbrev C : ℤ := 760000000
def h : Fin 1024 → ℤ := pair 8191 127 (pair 15 4 (pair 2 1 (fun _ : Fin 1018 => 0)))
def x : Fin 1024 → ℤ := pair (C*8191+371142) (C*127)
  (pair (C*15) (C*4) (pair (C*2) (C+448) (fun _ : Fin 1018 => 0)))

/--
id: F5023
from: [I0684, I0695, I0698, I0700, F4982, F4989, E04967]
keywords: [exact integer inputs, six active coordinates, canonical moments, near third]

The two small integer corrections realize precisely the
representative with the costly inverse and a common multiplier.
-/
theorem moments : num x h=16380*a ∧ den 8192 h=16380*b := by
  have p {n : ℕ} (i j k l : ℤ) (s t : Fin n → ℤ) :
      num (pair i j s) (pair k l t)=2*(i*k+j*l)+num s t := by
    simp only [num,pair,Fin.sum_univ_succ,Fin.cons_zero,Fin.cons_succ]
    ring
  have d {n : ℕ} (i j : ℤ) (s : Fin n → ℤ) :
      RatioDirection.norm (pair i j s)=i^2+(j^2+RatioDirection.norm s) := by
    simp only [RatioDirection.norm,pair,Fin.sum_univ_succ,Fin.cons_zero,Fin.cons_succ]
  unfold x h den
  rw [p,p,p,d,d,d]
  norm_num [C,num,RatioDirection.norm,a,b]

/--
id: F5024
from: [I0684, I0695, I0697, I0700, F4961, F4964, F5023, E04967]
keywords: [canonical direction, actual scale, bounded input, strict rounding]

The exact fraction is in the band and rounds strictly to all
six occupied positions and all zero positions.
-/
theorem genuine :
    cert x h 8192 a b ∧ RatioBand.band (num x h) (den 8192 h) ∧
    (∀ i, |x i|≤2^62) ∧ ∀ i, |2*(b*x i-a*h i)|<a := by
  have close (i : Fin 1024) : |2*(b*x i-a*h i)|<a := by
    refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun k => Fin.cases ?_ (fun l =>
      Fin.cases ?_ (fun m => Fin.cases ?_ (fun n => Fin.cases ?_ (fun _ => ?_) n) m) l) k) j) i
    all_goals simp only [x,h,pair,Fin.cons_zero,Fin.cons_succ]
    all_goals decide
  have ok : cert x h 8192 a b := by
    refine ⟨by decide,by decide,by rw [moments.1,moments.2]; ring,funext fun i => ?_⟩
    have c := abs_lt.mp (close i)
    exact (RadiusCrossing.nearest _ _ _ (by decide : 0<a)).mpr ⟨c.1.le,c.2⟩
  have reg : RatioBand.band a b := by unfold RatioBand.band; decide
  have src := (StripOrder.honest x h a b ok reg).1
  exact ⟨ok,StripPacket.original _ _ _ _ ok reg,fun i => (src i).trans (by decide),close⟩

/--
id: F5025
from: [I0696, I0697, I0698, I0700, F4957, F4980, F5023, F5024, E04967]
keywords: [forced denominator, reduced scale, unique representative, strict order]

At this row there is no alternative pair passing the order
and denominator limits. Reduction is not required as an input.
-/
theorem forced (p q : ℤ) (hq : 0<q) (cap : q≤16383)
    (fit : 16383*|q*num x h-p*den 8192 h|<den 8192 h) : p=a ∧ q=b := by
  rw [moments.1,moments.2] at fit
  have eq : q*a=p*b := by
    rw [show q*(16380*a)-p*(16380*b)=16380*(q*a-p*b) by ring,abs_mul,
      abs_of_pos (by decide : (0:ℤ)<16380)] at fit
    by_contra bad
    have z := Int.one_le_abs (sub_ne_zero.mpr bad)
    have hi : (16380:ℤ)*b < 16383*16380 := by decide
    linarith only [z,hi,fit]
  have key : b ∣ 1+a*v := by decide
  obtain ⟨k,hk⟩ := key
  have dvd : b ∣ q := ⟨q*k-p*v,by linear_combination q*hk-v*eq⟩
  obtain ⟨l,hl⟩ := dvd
  unfold b at hl
  have z : q=b := by unfold b; omega
  rw [z,mul_comm b a] at eq
  exact ⟨(mul_right_cancel₀ (by decide : b≠0) eq).symm,z⟩

/--
id: F5026
from: [I0695, I0697, I0699, I0700, F5022, F5024, F5025, E04967, E04969]
keywords: [attained price obstruction, chosen scale, mixed radix, any layout]

One bounded, canonical input forces both lower bounds for
every allowed positional plan passing the stated tests.
-/
theorem lower (p q t : ℤ) (r : ℕ) (xs : List ℕ)
    (hq : 0<q) (cap : q≤16383)
    (fit : 16383*|q*num x h-p*den 8192 h|<den 8192 h) :
    (uses 16 r xs → fits 16 p q t xs → 4≤r) ∧
    (uses 15 r xs → fits 15 p q t xs → 8≤r) := by
  obtain ⟨e,f⟩ := forced p q hq cap fit
  rw [e,f]
  exact minimum _ _ _

end Akita.RadixWitness
