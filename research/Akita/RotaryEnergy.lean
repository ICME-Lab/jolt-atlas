import Akita.TwoRotary
import Akita.ScoreBounds
import Akita.SwitchedTail

/-! I0775. Reuse the head root and both halves of each Q8 rotation. -/
namespace Akita.RotaryEnergy
open Finset HeadCover
variable {J : Type*} [Fintype J]

/--
id: F5792
from: [I0775, F2811, F4492, E05481]
keywords: [head root, energy, denominator, normalization]

The upper root inequality alone suffices for an energy bound.
-/
theorem denom (S h D : ℤ) (hs : 0≤S) (root : RootBySlacks.square S h)
    (hd : 128*h≤D) : 0<D ∧ 640^2*S ≤ D^2 := by
  obtain ⟨hh,_,hi⟩ := root
  have hpos : 0<h := by nlinarith
  have he : 25*S≤h^2 := by
    nlinarith [sq_nonneg (h-4)]
  constructor
  · omega
  · nlinarith [pow_le_pow_left₀ (by omega : 0≤128*h) hd 2]

/--
id: F5793
from: [I0775, F1110, F4492]
keywords: [rotary pair, signed gain, phase norm, orthogonal identity]

No independent bound on the two coordinates is necessary.
-/
theorem pair (x y a b c s G : ℤ) (ha : |a|≤G) (hb : |b|≤G)
    (phase : c^2+s^2≤257^2) :
    (c*(a*x)-s*(b*y))^2+(s*(a*x)+c*(b*y))^2 ≤
      257^2*G^2*(x^2+y^2) := by
  have g (u v : ℤ) (hu : |u|≤G) : (u*v)^2≤G^2*v^2 := by
    have z := pow_le_pow_left₀ (abs_nonneg u) hu 2
    rw [sq_abs] at z
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right z (sq_nonneg _)
  calc
    _ = (c^2+s^2)*((a*x)^2+(b*y)^2) := by ring
    _ ≤ 257^2*(G^2*(x^2+y^2)) := by
      refine mul_le_mul phase ?_ (by positivity) (by norm_num)
      rw [mul_add]
      exact add_le_add (g a x ha) (g b y hb)
    _ = _ := by ring

/--
id: F5794
from: [I0775, F3039, F4492, E05481]
keywords: [nearest quotient, half tie, quadratic error, signed numerator]

Use the sign-free square bound at either endpoint of the
rounding interval.
-/
theorem rounded (n D z : ℤ) (hd : 0<D) (out : RadiusCrossing.rn n D=z) :
    4*D^2*z^2 ≤ 6*n^2+3*D^2 := by
  have ⟨lo,hi⟩ := (RadiusCrossing.nearest n D z hd).mp out
  have e := mul_nonneg (show 0≤D+2*(n-D*z) by omega)
    (show 0≤D-2*(n-D*z) by omega)
  nlinarith only [e,sq_nonneg (3*n-2*D*z)]

/--
id: F5795
from: [I0775, F5793]
keywords: [rotated numerator, disjoint pairs, summed energy, gain ceiling]

Pair the two halves before summing over all frequencies.
-/
theorem numerators (x y a b c s u v : J → ℤ) (G : ℤ)
    (ha : ∀ i, |a i|≤G) (hb : ∀ i, |b i|≤G)
    (phase : ∀ i, c i^2+s i^2≤257^2)
    (hu : ∀ i, u i=c i*(a i*x i)-s i*(b i*y i))
    (hv : ∀ i, v i=s i*(a i*x i)+c i*(b i*y i)) :
    HeadCover.sq u+HeadCover.sq v ≤ 257^2*G^2*(HeadCover.sq x+HeadCover.sq y) := by
  unfold HeadCover.sq
  rw [← sum_add_distrib,← sum_add_distrib,mul_sum]
  apply sum_le_sum
  intro i _
  rw [hu,hv]
  exact pair _ _ _ _ _ _ _ (ha i) (hb i) (phase i)

/--
id: F5796
from: [I0775, F5792, F5794, F5795]
keywords: [integer energy, quotient radius, shared denominator, rotary head]

The numerator and denominator may vanish in energy only on
the input side. No division by the input energy is used.
-/
theorem head (n z : J → ℤ) (D h S G A : ℤ)
    (hs : 0≤S) (root : RootBySlacks.square S h) (hd : 128*h≤D)
    (hn : HeadCover.sq n ≤ 257^2*G^2*S)
    (out : ∀ i, RadiusCrossing.rn (n i) D=z i)
    (width : Fintype.card J=128)
    (budget : 6*257^2*G^2 ≤ (4*A^2-384)*640^2) : HeadCover.sq z ≤ A^2 := by
  obtain ⟨dp,de⟩ := denom S h D hs root hd
  have b : 0≤4*A^2-384 := by nlinarith [sq_nonneg G]
  have p := sum_le_sum (s:=univ) fun i _ => rounded (n i) D (z i) dp (out i)
  rw [← mul_sum,sum_add_distrib,← mul_sum,sum_const,card_univ,width,nsmul_eq_mul] at p
  norm_num at p
  have t := mul_le_mul_of_nonneg_right budget hs
  have u := mul_le_mul_of_nonneg_left de b
  apply le_of_mul_le_mul_left _ (show 0<4*D^2 by positivity)
  unfold HeadCover.sq at hn ⊢
  linarith only [p,t,u,hn]

/--
id: F5797
from: [I0775, F5796, F4492, E05481]
keywords: [gain budget, registered phase, universal radius, concrete constants]

Two sufficient gain ceilings and their integer radii.
-/
theorem ceilings :
    6*257^2*(4096:ℤ)^2 ≤ (4*2048^2-384)*640^2 ∧
    6*257^2*(32768:ℤ)^2 ≤ (4*16384^2-384)*640^2 := by decide

/--
id: F5798
from: [I0775, F1114, F5796]
keywords: [score spread, diagonal anchor, query energy, key energy]

One bounded diagonal fixes a representative for all score gaps.
-/
theorem spread (q a k : J → ℤ) (A : ℤ) (ha : 0≤A)
    (hq : HeadCover.sq q≤A^2) (hd : HeadCover.sq a≤A^2) (hk : HeadCover.sq k≤A^2) :
    |dot q a-dot q k|≤2*A^2 := by
  have u := ScoreBounds.cauchy q a A A ha ha hq hd
  have v := ScoreBounds.cauchy q k A A ha ha hq hk
  rw [abs_le] at u v ⊢
  constructor <;> nlinarith

end Akita.RotaryEnergy
