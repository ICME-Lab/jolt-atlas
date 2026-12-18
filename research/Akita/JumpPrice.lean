import Akita.KeepPrice

/-! I0712. Outward increments and parity at adjacent integer scales. -/
namespace Akita.JumpPrice
open RatioDirection RatioBracket RatioAngle KeepPrice Finset
open RadiusCrossing (rn nearest)

/--
id: F5280
from: [I0705, I0712, F3039, F5132, F5274, E05080, E05082]
keywords: [outward jump, signed tie, unit price, parity]

For a strictly beneficial unit step, the direction of the change
is determined by the current integer. A zero can only move down.
-/
theorem outward (x a h k : ℤ) (ha : 0<a) (now : rn x (a+1)=h)
    (jump : |k-h|≤1) (gain : 0<cost x a k h) :
    (0<h ∧ k=h+1 ∧ cost x a k h≤2*h) ∨
    (h≤0 ∧ k=h-1 ∧ cost x a k h≤ -2*h+a%2) := by
  have v := (nearest x (a+1) h (by omega)).mp now
  rw [add_mul,one_mul] at v
  rw [abs_le] at jump
  rcases (show k=h+1 ∨ k=h ∨ k=h-1 by omega) with e|e|e
  · have z : cost x a k h=2*x-2*(a*h)-a := by rw [e]; unfold cost value; ring
    left
    omega
  · simp [cost,e] at gain
  · have z : cost x a k h= -2*x+2*(a*h)-a := by rw [e]; unfold cost value; ring
    right
    omega

/--
id: F5281
from: [I0712, F5280, E05082]
keywords: [strictly positive price, reference direction, consecutive magnitudes]

A strictly beneficial step expresses the value at h using only
the integer chord h²+|h| and the price of keeping h.
-/
theorem decompose (x a h k : ℤ) (ha : 0<a) (now : rn x (a+1)=h)
    (jump : |k-h|≤1) (gain : 0<cost x a k h) :
    value x a h=a*(h^2+|h|)+|h| * cost x a k h ∧ cost x a k h≤2*|h|+a%2 := by
  rcases outward x a h k ha now jump gain with ⟨p,e,b⟩|⟨p,e,b⟩
  · rw [abs_of_pos p]
    exact ⟨by rw [e]; unfold cost value; ring,by omega⟩
  · rw [abs_of_nonpos p]
    exact ⟨by rw [e]; unfold cost value; ring,by omega⟩

/--
id: F5282
from: [I0712, F5281, E05082]
keywords: [two inequalities, adjacent scores, parity term, sharp jump]

A strict improvement forces a lower bound at the old code and
an upper bound at the new one.
-/
theorem bounds (x a h k : ℤ) (ha : 0<a) (now : rn x (a+1)=h)
    (jump : |k-h|≤1) (gain : 0<cost x a k h) :
    a*(h^2+|h|)+|h|≤value x a h ∧
    value x a k≤(a+2)*(h^2+|h|)+a%2*(|h|+1) := by
  obtain ⟨e,b⟩ := decompose x a h k ha now jump gain
  constructor
  · rw [e]
    refine add_le_add le_rfl ?_
    simpa using mul_le_mul_of_nonneg_left (show 1≤cost x a k h by omega) (abs_nonneg h)
  · have t := mul_le_mul_of_nonneg_left b (show 0≤|h|+1 by positivity)
    have v : value x a k = value x a h+cost x a k h := by unfold cost; ring
    rw [v,e]
    nlinarith only [t,sq_abs h]

variable {I : Type} [Fintype I]

/--
id: F5283
from: [I0278, I0706, I0712, F1880, F5147, E05079]
keywords: [parity, consecutive factors, shifted energy, mass]

The integral chord at zero has even sum.
-/
theorem parity (h : I → ℤ) : ∃ t : ℤ, RatioDirection.norm h+mass h=2*t := by
  refine ⟨∑ i, MomentTail.tri (-|h i|),?_⟩
  unfold RatioDirection.norm mass
  rw [mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [MomentTail.twice]
  nlinarith only [sq_abs (h i)]

end Akita.JumpPrice
