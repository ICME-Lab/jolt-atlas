import Akita.RadiusCrossing
import Akita.ActivationControl

/-! I0447. One low range expression for the last recurrent read,
including the step immediately across the two-word boundary. -/
namespace Akita.RadiusDigits
open Finset SharedDivisor RadiusCrossing

def width (d : ℤ) := if d ≤ 2^32 then (65536:ℤ) else 2^32
def mid (d : ℤ) := if d ≤ 2^32 then (0:ℤ) else 65536
def stride (d D : ℤ) := (D-width d)/65535

/--
id: F3047
from: [I0447, F3043, F3044, E03157, E03159]
keywords: [augmented epsilon, normalization, stabilizer, input budget]

The stabilizer is integral at all allowed row scales. Its square fits
beside the post-write read energy with the required initial margin. -/
theorem pad (x : I → ℤ) (D g : ℤ) (hd : 2^39 ≤ D ∧ D ≤ 2^40) (div : 2^22 ∣ D)
    (hg : 512 ≤ g ∧ g ≤ 2^20)
    (hx : (∑ i ∈ univ.erase (128:I), (x i)^2) ≤ (4800000*2^40)^2)
    (he : x 128 = D*g*536871/2^22) :
    x 128 * 2^22 = D*g*536871 ∧ epsMin ≤ x 128 ∧
      (∑ i, (x i)^2) ≤ (5000000*2^40)^2 := by
  have lb : (2:ℤ)^39*512 ≤ D*g :=
    mul_le_mul hd.1 hg.1 (by decide) (by omega)
  have ub : D*g ≤ (2:ℤ)^40*2^20 :=
    mul_le_mul hd.2 hg.2 (by omega) (by decide)
  have e : x 128*2^22=D*g*536871 := by
    rw [he,Int.ediv_mul_cancel (dvd_mul_of_dvd_left (dvd_mul_of_dvd_left div _) _)]
  refine ⟨e,by unfold epsMin; omega,?_⟩
  have cap := pow_le_pow_left₀ (show 0 ≤ x 128 by omega)
    (show x 128 ≤ 134218*2^40 by omega) 2
  rw [← sum_erase_add _ _ (mem_univ (128:I))]
  omega

/--
id: F3048
from: [I0447, F3041, E03158]
keywords: [common stride, radix change, adjacent divisors, threshold]

Both adjacent divisors use the same low width. A stride of zero
is required when crossing from just above 2^32 to 2^32. -/
theorem geometry (d D : ℤ) (lo : 1540000000 ≤ d) (hi : d ≤ 2^48)
    (con : d%65535=1) (side : D=d ∨ D=d-65535) :
    0 < D ∧ D ≤ 2^48 ∧ 0 ≤ stride d D ∧ stride d D ≤ width d ∧
      width d + stride d D*65535 = D := by
  unfold stride width
  split_ifs <;> omega

/--
id: F3049
from: [I0447, F1737, F1749, F2854, F3048, E03158]
keywords: [overlapping intervals, adjacent radius, virtual low, exact coverage]

Two or three ordinary 16-bit checks describe the whole residual
interval from zero to D−1. At most one moving coefficient is needed. -/
theorem digits (d D x : ℤ) (lo : 1540000000 ≤ d) (hi : d ≤ 2^48)
    (con : d%65535=1) (side : D=d ∨ D=d-65535) :
    (∃ h a, low 65536 h ∧ low 65536 a ∧
      low 65536 (x-stride d D*h-mid d*a)) ↔ low D x := by
  obtain ⟨_,_,h0,h1,e⟩ := geometry _ _ lo hi con side
  have cover : IntervalStride.enc (width d) 65535 (stride d D) x ↔ low D x := by
    rcases h0.eq_or_lt with z|p
    · rw [← z,zero_mul,add_zero] at e
      unfold IntervalStride.enc
      rw [← z]
      simp only [zero_mul,sub_zero]
      constructor
      · rintro ⟨h,_,_,r⟩
        rwa [← e]
      · intro r
        exact ⟨0,le_rfl,by decide,by rwa [e]⟩
    · rw [IntervalStride.image _ _ _ _ (by decide) ⟨p,h1⟩,e]
  have inner (y : ℤ) :
      (∃ a, low 65536 a ∧ low 65536 (y-mid d*a)) ↔ low (width d) y := by
    unfold mid width
    split_ifs
    · simp only [zero_mul,sub_zero]
      exact ⟨fun ⟨_,_,r⟩ => r, fun r => ⟨0,by unfold low; decide,r⟩⟩
    · have h := digit 65536 0 65536 y (by decide)
      rw [mul_zero] at h
      exact h
  rw [← cover]
  constructor
  · rintro ⟨h,a,⟨h0',h1'⟩,ha,hr⟩
    exact ⟨h,h0',by omega,(inner _).mp ⟨a,ha,hr⟩⟩
  · rintro ⟨h,b,c,m⟩
    obtain ⟨a,u,v⟩ := (inner _).mpr m
    exact ⟨h,a,⟨b,by omega⟩,u,v⟩

/--
id: F3050
from: [I0447, F3039, F3048, F3049, F3026, E03157, E03158]
keywords: [Akita fp64, modular lift, signed integer, asymmetric bounds]

Allow the full signed 16-bit code before checking the radius.
Bound the difference itself to avoid twice the worst reconstructed word. -/
theorem lift (d D x z : ℤ) (lo : 1540000000 ≤ d) (hi : d ≤ 2^48)
    (con : d%65535=1) (side : D=d ∨ D=d-65535)
    (hx : |x| ≤ 5000000*2^40) (hz : |z| ≤ 32768) :
    (∃ h a r : ℤ, low 65536 h ∧ low 65536 a ∧ low 65536 r ∧
     (x : ZMod RoundTie.P) =
       ((D*z-D/2+stride d D*h+mid d*a+r : ℤ) : ZMod RoundTie.P)) ↔ rn x D=z := by
  obtain ⟨hd,hm,_,_,_⟩ := geometry _ _ lo hi con side
  rw [nearest _ _ _ hd]
  have cap : |D*z| ≤ (2:ℤ)^48*32768 := by
    rw [abs_mul,abs_of_pos hd]
    exact mul_le_mul hm hz (abs_nonneg _) (by decide)
  constructor
  · rintro ⟨h,a,r,hh,ha,hr,m⟩
    have ok : low D (stride d D*h+mid d*a+r) :=
      (digits _ _ _ lo hi con side).mp
        ⟨h,a,hh,ha,by rwa [show stride d D*h+mid d*a+r-stride d D*h-mid d*a=r by ring]⟩
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at m
    unfold low at ok
    rw [abs_le] at hx cap
    have := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs m (by norm_num [RoundTie.P]; omega)
    omega
  · intro h
    have t : low D (x+D/2-D*z) := by unfold low; omega
    obtain ⟨u,v,h1,h2,h3⟩ := (digits _ _ _ lo hi con side).mpr t
    refine ⟨u,v,_,h1,h2,h3,?_⟩
    congr 1
    ring

/--
id: F3051
from: [I0447, F3048, F3049, F3050, F2856, E03158]
keywords: [projected remainder, pivot, divisor, mixed radix, linear terminal]

Clear the step once. After binding the alphabet, a projected residual
needs D times the combined code and high digit. The middle digit vanishes
on short rows. The row pivot selects which adjacent D appears. -/
theorem clear (d D x z h a : ℤ) (lo : 1540000000 ≤ d) (hi : d ≤ 2^48)
    (con : d%65535=1) (side : D=d ∨ D=d-65535) :
    65535*(x+D/2-D*z-stride d D*h-mid d*a) =
      65535*(x+D/2-mid d*a)+width d*h-D*(65535*z+h) := by
  have e := (geometry _ _ lo hi con side).2.2.2.2
  linear_combination -h*e

end Akita.RadiusDigits
