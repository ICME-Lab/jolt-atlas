import Akita.OctalPacket

/-! I0702. Realize the residual probes by exact ratios on a
single axis and require the specified least dyadic width. -/
namespace Akita.ProbeScale
open OctalFrame StripFrame
open StripGrid (K jump)
open RadixUpper (chunks)
open RatioDirection (cert num den)
open NearLift (Row)

abbrev admissible (m : ℕ) (a b : ℤ) :=
  0<b ∧ b≤8192 ∧ b ∣ 8192 ∧ Int.gcd a b=1 ∧
  720995226*b≤a ∧ a<805224406*b ∧
  2≤m ∧ b≤(2:ℤ)^m ∧ (m=2 ∨ (2:ℤ)^m<2*b)

def axis (t : ℤ) : Row := fun i => if i=0 then t else 0
def src (a b : ℤ) := axis (a*(8192/b))
abbrev h := axis 8192

variable {m : ℕ} {a b : ℤ}

/--
id: F5066
from: [I0684, I0697, I0700, I0702, F3039, F4961, F4964, F5024, E04979, E04985]
keywords: [axis witness, exact ratio, integral direction, denominator divisor]

All these reduced scales are attained exactly by a row with one
nonzero coordinate. The author makes no rounding error at that row.
-/
theorem genuine (ok : admissible m a b) :
    cert (src a b) h 8192 a b ∧ RatioBand.band (num (src a b) h) (den 8192 h) ∧
    (∀ i, |src a b i|≤2^62) ∧ b*num (src a b) h=a*den 8192 h := by
  obtain ⟨hb,_,dvd,_,l,r,_⟩ := ok
  have ha : 0<a := by omega
  have full : b*(8192/b : ℤ)=8192 := Int.mul_ediv_cancel' dvd
  have moments : b*num (src a b) h=a*den 8192 h := by
    simp [num,den,RatioDirection.norm,h,src,axis]
    linear_combination 16384*a*full
  have code : cert (src a b) h 8192 a b := by
    refine ⟨ha,hb,moments,funext fun i => ?_⟩
    have eq : b*src a b i=a*h i := by
      simp only [src,h,axis]
      split
      · linear_combination a*full
      · ring
    exact (RadiusCrossing.nearest _ _ _ ha).mpr (by rw [eq]; omega)
  have reg : RatioBand.band a b := ⟨l,r⟩
  have cap := (StripOrder.honest _ _ _ _ code reg).1
  exact ⟨code,StripPacket.original _ _ _ _ code reg,fun i => (cap i).trans (by decide),moments⟩

/--
id: F5067
from: [I0696, I0697, I0700, I0702, F4754, F4922, F4957, F5025, F5066, E04985]
keywords: [unique reduced denominator, scale equality, axis direction, strict approximation]

Every reduced pair passing the order test at the exact row
is the original pair. Nonreduced multiples would change the width.
-/
theorem forced (ok : admissible m a b) (p q : ℤ) (hq : 0<q) (red : Int.gcd p q=1)
    (fit : 16383*|q*num (src a b) h-p*den 8192 h|<den 8192 h) :
    p=a ∧ q=b := by
  have eq := (genuine ok).2.2.2
  have hd := RatioDirection.positive 8192 h (by decide)
  obtain ⟨hb,cap,_,cop,_⟩ := ok
  have exactRatio : q*a=p*b := by
    have t : b*(q*num (src a b) h-p*den 8192 h)=(q*a-p*b)*den 8192 h := by
      linear_combination q*eq
    have cost := mul_lt_mul_of_pos_left fit hb
    by_contra bad
    have z := Int.one_le_abs (sub_ne_zero.mpr bad)
    have gap := mul_le_mul_of_nonneg_right z hd.le
    have same := congrArg abs t
    rw [abs_mul,abs_mul,abs_of_pos hb,abs_of_pos hd] at same
    have top := mul_le_mul_of_nonneg_right (show b≤16383 by omega) hd.le
    linarith only [gap,same,top,cost]
  obtain ⟨v,k,hk⟩ := StripStep.inverse a b cop
  obtain ⟨w,j,hj⟩ := StripStep.inverse p q red
  have qt : b ∣ q := ⟨q*k-p*v,by linear_combination q*hk-v*exactRatio⟩
  have bt : q ∣ b := ⟨b*j-a*w,by linear_combination b*hj+w*exactRatio⟩
  have u := le_antisymm (Int.le_of_dvd hb bt) (Int.le_of_dvd hq qt)
  rw [u,mul_comm b a] at exactRatio
  exact ⟨(mul_right_cancel₀ hb.ne' exactRatio).symm,u⟩

/--
id: F5068
from: [I0697, I0699, I0700, I0701, I0702, F4922, F4936, F4996, F5030, F5031, F5033, F5034, F5044, F5045, E04985]
keywords: [least width, plan existence, exact representative, octal reader]

The selected width is precisely the least width in the scale
construction. An actual reader plan exists at this width.
-/
theorem plan (ok : admissible m a b) : ∃ p : Plan a b 0, p.m=m := by
  obtain ⟨hb,cap,_,cop,l,r,lo,word,least⟩ := ok
  obtain ⟨n,p,hi,minimal,_⟩ := WindowWidth.choose a b hb (by omega) l r.le
  have width : n=m := by
    have a := p.first
    have h := p.word
    rcases lt_trichotomy n m with lt|eq|gt
    · have := pow_le_pow_right₀ (by decide : (1:ℤ)≤2) (show n+1≤m by omega)
      rw [pow_succ] at this
      omega
    · exact eq
    · have := pow_le_pow_right₀ (by decide : (1:ℤ)≤2) (show m+1≤n by omega)
      rw [pow_succ] at this
      omega
  subst n
  obtain ⟨v,hv⟩ := StripStep.inverse a b cop
  let L := RadixFold.floor b v 0 (chunks m)
  let U := L+RadixPrice.price b v 0 (chunks m)
  have f := frame m a b v L U p (RadixFold.move b v 0 (chunks m))
    (fun r _ => RadixFold.band _ _ _ _ _) (by
      intro r hr
      rw [← (RadixUpper.layout m hi).1] at hr
      simpa only [pow_zero,one_mul] using RadixFold.law b v 0 (chunks m) r hb hr)
  have cap' := RadixUpper.room m b v (jump m a b) hb p.first hi least
  obtain ⟨z,hz⟩ := shifts _ _ _ a b v 8192 (K m) 0 _ _ f (by omega) hb (by decide) (by
    unfold lowEnd highEnd U
    rw [abs_eq_max_neg] at cap'
    omega)
  exact ⟨⟨m,v,z,p,hi,hv,hz⟩,rfl⟩

end Akita.ProbeScale
