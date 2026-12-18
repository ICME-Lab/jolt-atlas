import Akita.RatioAngle
import Akita.RatioBracket
import Akita.MomentTail

/-! I0706. Two integer chords at a prescribed RMS magnitude.
Only the upper rounded direction is used. -/
namespace Akita.EnergyChord
open Finset RatioDirection RatioAngle RatioBracket
variable {I : Type} [Fintype I]

/--
id: F5147
from: [I0278, I0608, I0685, I0706, F1880, F1881, F4091, F4770, E05020]
keywords: [integer chord, mass, energy, consecutive magnitudes]

Sum the chord below the integer square function at any adjacent pair.
-/
theorem line (h : I → ℤ) (b : ℤ) :
    (2*b+1)*mass h ≤ RatioDirection.norm h+Fintype.card I*(b*(b+1)) := by
  have each (i : I) : (2*b+1)*|h i|≤(h i)^2+b*(b+1) := by
    linarith only [MomentTail.pos (|h i|-b),MomentTail.twice (|h i|-b),sq_abs (h i)]
  have all := sum_le_sum (s:=univ) fun i _ => each i
  rwa [← mul_sum,sum_add_distrib,sum_const,card_univ,nsmul_eq_mul] at all

/--
id: F5148
from: [I0608, I0684, I0706, F4091, F4768, F5147, E05018, E05020]
keywords: [RMS cap, closed upper score, energy ceiling, half ties]

The upper chord allows exact ties and does not require a stabilizer.
-/
theorem top (h : I → ℤ) (b : ℤ) (hb : 0<b)
    (u : RatioDirection.norm h-mass h≤Fintype.card I*b^2) :
    2*mass h≤Fintype.card I*(2*b+1) ∧
    2*RatioDirection.norm h≤Fintype.card I*(2*b^2+2*b+1) := by
  have m : 2*mass h≤Fintype.card I*(2*b+1) := by
    apply le_of_mul_le_mul_left _ hb
    linarith only [u,line h b]
  exact ⟨m,by linarith only [m,u]⟩

/--
id: F5149
from: [I0608, I0684, I0706, F4091, F4768, F5147, E05018, E05020]
keywords: [RMS floor, integer chord, short slack, lower energy bound]

The lower chord charges only (2b−1)/(2b) of the permitted shortfall.
-/
theorem bottom (h : I → ℤ) (b t : ℤ) (hb : 0<b)
    (l : Fintype.card I*b^2≤RatioDirection.norm h+mass h+t) :
    Fintype.card I*b*(2*b^2-2*b+1)-(2*b-1)*t≤2*b*RatioDirection.norm h := by
  linarith only [line h (b-1),mul_le_mul_of_nonneg_left l (show 0≤2*b-1 by omega)]

/--
id: F5150
from: [I0608, I0684, I0705, I0706, F3039, F4089, F4090, F4768, F5125, E05018]
keywords: [nearest code, upper score, mixed moment, absolute mass]

The score lies within d times the absolute mass of d(S−R²).
The scale need not be optimal.
-/
theorem envelope (x h : I → ℤ) (R d : ℤ) (hd : 0<d) (rounds : code x d 1=h) :
    |score x h R d-d*(RatioDirection.norm h-R^2)|≤d*mass h := by
  have e : score x h R d-d*(RatioDirection.norm h-R^2)=∑ i, 2*(x i-d*h i)*h i := by
    have t : num x h-2*d*RatioDirection.norm h=∑ i, 2*(x i-d*h i)*h i := by
      simp only [num,RatioDirection.norm,mul_sum,← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by ring
    rw [← t]
    unfold score den
    ring
  unfold mass
  rw [e,mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  have eq := congrFun rounds i
  simp only [code,one_mul] at eq
  have t := (RadiusCrossing.nearest _ _ _ hd).mp eq
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (abs_le.mpr ⟨t.1,t.2.le⟩) (abs_nonneg _)

/--
id: F5151
from: [I0608, I0705, I0706, F4090, F5129, F5150, E05018, E05020]
keywords: [short comparison, signed score, two mass bounds, ceiling division]

A bounded upper slack is enough to invoke both integer chords.
-/
theorem strip (x h : I → ℤ) (R d t : ℤ) (hd : 0<d) (rounds : code x d 1=h)
    (v : score x h R d≤0) (short : -score x h R d<d*(t+1)) :
    RatioDirection.norm h-mass h≤R^2 ∧ R^2≤RatioDirection.norm h+mass h+t := by
  have m := abs_le.mp (envelope x h R d hd rounds)
  constructor
  · apply le_of_mul_le_mul_left _ hd
    linarith only [m.1,v]
  · by_contra! z
    have r : RatioDirection.norm h+mass h+t+1≤R^2 := by omega
    linarith only [mul_le_mul_of_nonneg_left r hd.le,m.2,short]

end Akita.EnergyChord
