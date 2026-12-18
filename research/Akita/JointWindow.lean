import Akita.CeilingPacket

/-! I0708. Adjacent maximizers and a joint interval for both slacks. -/
namespace Akita.JointWindow
open RatioDirection RatioAngle RatioBracket TernaryCell TernaryRow CeilingEnergy CeilingPacket
open SharedDivisor (low)

def region (e g : ℤ) := 0≤e ∧ 0≤g ∧ 133953643≤e+g ∧ e+g≤134482844

/--
id: F5181
from: [I0684, I0705, I0708, F4755, F5129, E05024]
keywords: [secant slope, two maximizers, denominator sandwich, score difference]

The difference of the two maxima lies between the two
denominators times the step, with ties allowed.
-/
theorem sandwich {I : Type} [Fintype I] (x h k : I → ℤ) (R a d : ℤ)
    (ha : 0<a) (hd : 0<d) (u : code x d 1=h) (l : code x a 1=k) :
    (d-a)*den R h≤score x k R a-score x h R d ∧
    score x k R a-score x h R d≤(d-a)*den R k := by
  have b := maximize x h R a 1 ha
  have c := maximize x k R d 1 hd
  rw [l] at b
  rw [u] at c
  unfold score
  constructor <;> linarith only [b,c]

/--
id: F5182
from: [I0608, I0706, I0708, F5147, F5150, E05024]
keywords: [lower witness, canonical energy, absolute mass, positive slack]

One extra chord bounds the predecessor energy despite a positive score.
-/
theorem predecessor (x k : Row) (a : ℤ) (ha : 109221≤a)
    (near : code x a 1=k) (small : score x k 8192 a≤W) :
    RatioDirection.norm k≤67373981 ∧ mass k≤262660 := by
  have b := (abs_le.mp (EnergyChord.envelope x k 8192 a (by omega) near)).1
  have c : RatioDirection.norm k-8192^2-mass k<2458 := by
    apply lt_of_mul_lt_mul_left _ (by omega : 0≤a)
    unfold W at small
    linarith only [small,b,ha]
  have z := EnergyChord.line k 256
  norm_num at z
  omega

/--
id: F5183
from: [I0705, I0706, I0708, F5154, F5181, F5182, E05024]
keywords: [joint slack interval, canonical witnesses, adjacent scales, strip coverage]

The full signed scale interval admits one narrow diagonal region
for every canonical pair with the two old range bounds.
-/
theorem canonical (x h k : Row) (d t : ℤ) (hd : admissible t d)
    (u : code x d 1=h) (l : code x (d-1) 1=k)
    (v : low W (-score x h 8192 d)) (w : low W (score x k 8192 (d-1)-1)) :
    region (-score x h 8192 d) (score x k 8192 (d-1)-1) := by
  have c := (CeilingEnergy.window _ _ _ _ _ hd u v rfl).1
  have h₁ := hd.2.1
  have h₂ := hd.2.2.1
  have b := (predecessor _ _ _ (by omega : 109221≤d-1) l (by have := w.2; omega)).1
  have z := sandwich x h k 8192 (d-1) d (by omega) (by omega) u l
  rw [show d-(d-1)=1 by omega,one_mul,one_mul] at z
  unfold den at z
  unfold charge allowance at c
  exact ⟨v.1,w.1,by omega,by omega⟩

/--
id: F5184
from: [I0705, I0706, I0708, F5140, F5164, F5183, E05024]
keywords: [joint word coverage, previous nearest direction, honest encoding]

Only the existence proof needs the predecessor to be canonical.
-/
theorem slant (x s u : Row) (d t c r : ℤ) (hd : admissible t d)
    (ok : plan d c r) (acc : accepts x s u 8192 (d-1) d c r)
    (prev : prior s=code x (d-1) 1) :
    region (front x s d) (back x s d) := by
  have pos : 0<d := by have := hd.2.2.1; omega
  have n := (TernaryRow.decode _ _ _ _ _ _ _ _ pos ok acc).1
  have p := slacks _ _ _ _ _ _ pos ok acc
  exact canonical x (current s) (prior s) d t hd n prev.symm p.1 p.2

end Akita.JointWindow
