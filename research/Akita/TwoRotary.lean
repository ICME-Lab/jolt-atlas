import Akita.HeadFold
import Akita.RootGrid

/-! I0656. Scale the high digit inside a hidden dyadic head.
Only the output and two virtual words need range checks. -/
namespace Akita.TwoRotary
open SharedDivisor RoundTie RootBySlacks RadiusCrossing
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def test (d c s z x o a u l : Z) :=
  2*u=2*a+2*s*(x-a)+z-2*z*o ∧
  131072*l=65536*(2*x+d-1+s-2*d*o+2*(s*65536-z))-2*(d-65536+c-z+s*65536)*a

def accept (d c s z x o : Z) :=
  ∃ (a : Z) (u l : ℤ), low 65536 u ∧ low 65536 l ∧ test d c s z x o a u l

/--
id: F4489
from: [I0656, F0049, E04671]
keywords: [direct guard, hidden flag, honest high digit, completeness]

A passing arbitrary auxiliary slot has a replacement from the
ordinary word alphabet. In the direct case even that slot is unused.
-/
theorem canonical (d c s z x o : Z) (flag : (s=0 ∧ z=0) ∨ (s=1 ∧ z=d ∧ c=0))
    (ok : accept d c s z x o) :
    ∃ a u l : ℤ, low 65536 a ∧ low 65536 u ∧ low 65536 l ∧ test d c s z x o a u l := by
  obtain ⟨a,u,l,hu,hl,h⟩ := ok
  rcases flag with ⟨rfl,rfl⟩|⟨rfl,rfl,rfl⟩
  · have e : (u:Z)=a := by
      apply mul_left_cancel₀ (show (2:Z) ≠ 0 by decide)
      simpa using h.1
    exact ⟨u,u,l,hu,hu,hl,by rw [e]; rw [e] at h; exact h⟩
  · refine ⟨0,u,l,by unfold low; decide,hu,hl,?_⟩
    obtain ⟨v,w⟩ := h
    unfold test
    rw [Int.cast_zero]
    constructor <;> first | linear_combination v | linear_combination w

/--
id: F4490
from: [I0656, F0049, F3039, F4130]
keywords: [small rotary divisor, half tie, complement, no extra trace read]

The two virtual queries enforce a short even divisor by the
complementary low interval. The output has an independent range check.
-/
theorem direct (x d o : ℤ) (bound : 0 < d ∧ d < 65536) (even : 2*(d/2)=d)
    (hx : |x| ≤ 2^60) (ho : |o| ≤ 32768) :
    accept d 0 1 d x o ↔ rn x d=o := by
  have two : (2:Z) ≠ 0 := by decide
  have big : (131072:Z) ≠ 0 := by decide
  have p := congrArg (fun t : ℤ => (t:Z)) even
  push_cast at p
  constructor
  · rintro ⟨a,u,l,hu,hl,e,f⟩
    have r : ((x+d/2-d*o:ℤ):Z)=u := by
      apply mul_left_cancel₀ two
      push_cast
      linear_combination p - e
    have t : ((x+d/2-d*o+65536-d:ℤ):Z)=l := by
      apply mul_left_cancel₀ big
      push_cast
      linear_combination 65536 * p - f
    refine RotationGuard.lift x d 0 0 o 0 u l (Or.inl ⟨bound.1,bound.2,rfl,rfl⟩)
      hx ho (by unfold low; decide) hu hl ?_ (by simpa using r)
    rw [RotationGuard.guard,if_pos (show d < RotationGuard.B from bound.2)]
    rw [Int.cast_sub,Int.cast_add,← r]
    simpa only [Int.cast_sub,Int.cast_add] using t
  · intro h
    have hi := (nearest x d o bound.1).mp h
    refine ⟨0,x+d/2-d*o,x+d/2-d*o+65536-d,?_,?_,?_⟩
    · unfold low
      omega
    · unfold low
      omega
    unfold test
    push_cast
    constructor
    · linear_combination p
    · linear_combination 65536 * p

/--
id: F4491
from: [I0656, F0049, F1755, F2757, F2808, F3039]
keywords: [odd stride, scaled high, cleared denominator, dyadic band, integer lift]

The interior test is the odd-stride mass relation after clearing
the public radix. Neither a third query nor a public exponent enters.
-/
theorem interior (x d m b t o : ℤ) (hm : 1 ≤ m) (ht : 0 < t)
    (base : t*(2*m)=65536) (hb : 0 ≤ b ∧ b < 32768)
    (shape : d=65536+(2*b+1)*(2*m-1)) (hx : |x| ≤ d*2^23) (ho : |o| ≤ 32768) :
    accept d (2*b+1:ℤ) 0 0 x o ↔ rn x d=o := by
  have pos : 0 < d := by
    have := mul_nonneg (show 0 ≤ 2*b+1 by omega) (show 0 ≤ 2*m-1 by omega)
    omega
  have odd : 2*((d-1)/2)=d-1 := by rw [shape]; ring_nf; omega
  have p := congrArg (fun v : ℤ => (v:Z)) odd
  have e := congrArg (fun v : ℤ => (v:Z)) base
  have f := congrArg (fun v : ℤ => (v:Z)) shape
  push_cast at p e f
  have nz : (2:Z)*(m:Z) ≠ 0 := by
    intro r
    rw [r,mul_zero] at e
    exact (by decide : (0:Z) ≠ 65536) e
  have rel (u l : ℤ) :=
    RootGrid.replaceHigh (t:Z) m (2*b+1) u ((x+(d-1)/2-d*o-l:ℤ):Z) d e f
      (isUnit_iff_ne_zero.mpr nz)
  have form : rn x d=o ↔ o=(2*x+d)/(2*d) := by
    rw [← IntervalStride.half x d o (d/2) (d%2) pos (by omega) (by unfold low; omega),
        nearest _ _ _ pos]
    unfold low
    omega
  rw [form,← MassGrid.channel x d o m b t hm ht base hb shape hx (by omega)]
  have two : (2:Z) ≠ 0 := by decide
  constructor
  · rintro ⟨a,u,l,hu,hl,j,k⟩
    have eq : (u:Z)=a := by apply mul_left_cancel₀ two; simpa using j
    rw [← eq] at k
    refine ⟨u,l,hu,hl,?_⟩
    rw [Int.cast_mul,Int.cast_mul]
    convert (rel u l).mpr ?_ using 1
    · push_cast
      rfl
    apply mul_left_cancel₀ two
    push_cast at k ⊢
    linear_combination 65536 * p - k
  · rintro ⟨u,l,hu,hl,k⟩
    have j := (rel u l).mp (by simpa only [Int.cast_mul,Int.cast_add,Int.cast_ofNat] using k)
    refine ⟨u,u,l,hu,hl,by simp,?_⟩
    push_cast at j ⊢
    linear_combination 65536 * p - 2 * j

/--
id: F4492
from: [I0656, F2811, F3039, O0354]
keywords: [rotary coefficient, signed output, energy, 4B, floor root]

A signed gain and a Q8 phase per term suffice. The tighter
26215 bound also leaves both signed endpoints unused.
-/
theorem envelope (S x y g f h d : ℤ) (sq : square S h) (top : S ≤ 2^53)
    (pair : x^2 ≤ S ∧ y^2 ≤ S) (coeff : |g|+|f| ≤ 16777216)
    (hd : 128*h ≤ d) :
    |g*x+f*y| ≤ d*26215 ∧ |rn (g*x+f*y) d| ≤ 26215 := by
  have ⟨a,_,b,_⟩ := RootGrid.rootRadius S x h ⟨pair.1,top⟩ sq.1 sq.2
  have c := (RootGrid.rootRadius S y h ⟨pair.2,top⟩ sq.1 sq.2).2.2.1
  have r := abs_add_le (g*x) (f*y)
  rw [abs_mul,abs_mul] at r
  have t : |g*x+f*y| ≤ d*26215 := by
    nlinarith only [r,hd,a,mul_le_mul_of_nonneg_left b (abs_nonneg g),
      mul_le_mul_of_nonneg_left c (abs_nonneg f),
      mul_le_mul_of_nonneg_right coeff (show 0 ≤ h by omega)]
  have dp : 0 < d := by omega
  have i := (nearest (g*x+f*y) d (rn (g*x+f*y) d) dp).mp rfl
  refine ⟨t,?_⟩
  rw [abs_le] at t ⊢
  constructor
  · by_contra! k
    nlinarith [mul_le_mul_of_nonneg_left (show rn (g*x+f*y) d ≤ -26216 by omega) dp.le]
  · by_contra! k
    nlinarith [mul_le_mul_of_nonneg_left (show 26216 ≤ rn (g*x+f*y) d by omega) dp.le]

/--
id: F4493
from: [I0656, F0049, F4147, F4149, F4211, F4490, F4491, F4492]
keywords: [hidden denominator, two range queries, rotary head, joint certificate]

Under the existing hidden head checks, a tested signed output passes
exactly at the registered rotation. This covers both branches.
-/
theorem head (S A C L U q v b r w x y g f o : ℤ) (s z : Z)
    (hs : low (2^53) S) (ok : DyadicHead.certificate S A C L U q v b r w s z)
    (pair : x^2 ≤ S ∧ y^2 ≤ S) (coeff : |g|+|f| ≤ 16777216) (short : |o| ≤ 32768) :
    ∃ h i, square S h ∧ BandCode.ref h q i b r ∧ (i:Z)=s ∧
      (accept (64*((A:Z)+C)+r) (2*(b:Z)+1-s) s z (g*x+f*y:ℤ) o ↔
        rn (g*x+f*y) (128*h+r)=o) := by
  obtain ⟨i,rfl,rfl,c⟩ := DyadicHead.recover _ _ _ _ _ _ _ _ _ _ _ _ ok
  obtain ⟨h,ph,sq,e,m,rf⟩ := HeadWitness.sound _ _ _ _ _ _ _ _ _ _ hs c
  refine ⟨h,i,sq,rf,rfl,?_⟩
  have rise := m.2.2.2.2.2.2.1
  have lim := (envelope _ _ _ _ _ _ (128*h+r) sq hs.2.le pair coeff (by omega)).1
  have de : 64*((A:Z)+C)+r=((128*h+r:ℤ):Z) := by
    rw [← Int.cast_add, e]
    push_cast
    ring
  rw [de,e]
  have adm := (BandCode.outputs _ _ _ _ _ ph m).1
  rcases rf with ⟨d,rfl,rfl,rfl,rfl⟩|⟨_,rfl,j,hj,_,k,_,d⟩
  · simp only [Int.cast_zero,Int.cast_one,add_zero]
    have big : |g*x+f*y| ≤ 2^60 := by omega
    convert direct (g*x+f*y) (128*h) o (by omega) (by omega) big short using 2
    push_cast
    ring
  · have ub : 0 ≤ b ∧ b < 32768 := by
      unfold RotationGuard.admissible RotationGuard.B at adm
      omega
    have base : (2:ℤ)^(15-j)*(2*2^j)=65536 := by
      rw [← mul_assoc,mul_comm _ 2,mul_assoc,← pow_add]
      rw [show 15-j+j=15 by omega]
      decide
    rw [k] at d
    rw [Int.cast_zero,mul_zero,zero_mul,Int.cast_zero,sub_zero]
    have ce : (2:Z)*(b:Z)+1=((2*b+1:ℤ):Z) := by push_cast; rfl
    rw [ce]
    exact interior (g*x+f*y) (128*h+r) (2^j) b (2^(15-j)) o
      (one_le_pow₀ (by decide)) (by positivity) base ub d (by omega) short

section
open Finset
variable {F : Type*} [CommRing F] {J : Type*} [Fintype J]

/--
id: F4494
from: [I0656, F4216, E04671]
keywords: [field half, radix inverse, quadratic form, virtual remainder]

The affine reads with row-dependent coefficients implement exactly
the two cleared tests. j and k are public inverses.
-/
theorem cleared (j k d c s z x o a : F) (half : 2*j=1) (radix : 65536*k=1) :
    2*(a+s*(x-a)+z*(j-o)) = 2*a+2*s*(x-a)+z-2*z*o ∧
    131072*(x+j*(d-1+s)-d*o-(d-65536+c-z+s*65536)*k*a+s*65536-z) =
      65536*(2*x+d-1+s-2*d*o+2*(s*65536-z))-2*(d-65536+c-z+s*65536)*a := by
  constructor
  · linear_combination z * half
  · linear_combination 65536 * (d-1+s) * half - 2*(d-65536+c-z+s*65536)*a * radix

/--
id: F4495
from: [I0656, F4217, F4494]
keywords: [rotation, channel fold, hidden divisor, transpose, seven factors]

With one common channel vector the two words keep the four
existing head factors s,d,c,z. No contraction with q is needed here.
-/
theorem contract (j k d c s z u v : F) (p x a o : J → F) :
    let W := ∑ i, p i
    let X := ∑ i, p i*x i
    let Y := ∑ i, p i*a i
    let O := ∑ i, p i*o i
    (∑ i, p i *
      (u*(x i+j*(d-1+s)-d*o i-(d-65536+c-z+s*65536)*k*a i+s*65536-z) +
       v*(a i+s*(x i-a i)+z*(j-o i)))) =
      u*(X-j*W)+(v+65536*k*u)*Y +
      s*(u*((j+65536)*W-65536*k*Y)+v*(X-Y)) +
      d*(u*(j*W-O-k*Y)) + c*(-u*k*Y) + z*(u*(k*Y-W)+v*(j*W-O)) := by
  dsimp only
  simp only [mul_sum,← sum_add_distrib,← sum_sub_distrib]
  apply sum_congr rfl
  intros
  ring

/--
id: F4496
from: [I0656, F4218, F4495]
keywords: [row moments, dyadic scale, contracted reads, degree two]

Take the four coefficients of the previous contraction as inputs.
The seven row products include all seven hidden head checks.
-/
theorem moment (H q s b r z A V S f g i l t₀ t₁ t₂ t₃ t₄ t₅ t₆ : F) :
    let d := 64*H+r
    let c := 2*b+1-s
    H*(t₀*H) + (q+1)*(t₁*V-t₆*c+t₃*s) +
      s*(f+t₂*(s-1)-t₃+t₄*b-64*t₅*H+65536*t₆) +
      d*(g+t₆) + c*(i+t₆) + z*(l+t₅-t₆) +
      (A-4295)*(4*t₀) - 128*t₀*S =
    s*f+d*g+c*i+z*l + 32768*t₁+65536*t₆ +
      t₀*(H^2+4*A-128*S-17180)+t₁*((q+1)*V-32768)+t₂*(s*(s-1))+
      t₃*(s*q)+t₄*(s*b)+t₅*(z-64*s*H)+t₆*(d-65536*(1-s)-z-q*c) := by
  dsimp only
  have e := HeadFold.moment 0 H q s b r z A V S 0 0 0 0 0 0 t₀ t₁ t₂ t₃ t₄ t₅ t₆
  dsimp only at e
  linear_combination e

end

end Akita.TwoRotary
