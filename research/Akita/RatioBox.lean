import Akita.RatioDirection

/-! I0684. There is a canonical certificate for every nonzero input.
Restrict only the existence argument to a box. -/
namespace Akita.RatioBox
open Finset RatioDirection
variable {I : Type} [Fintype I]

def bounded (h : I → ℤ) (R : ℤ) := ∀ i, |h i| ≤ R

/--
id: F4760
from: [I0553, I0684, F3726, F3727, F4756, E04832, E04836]
keywords: [signed axis test, finite box, exact coordinate cap, rational scale]

Testing just the signed radius-sized axes bounds each unrounded
coordinate in code units. No sign assumption on p is needed.
-/
theorem axis (x : I → ℤ) (R p q : ℤ) (hr : 0 < R)
    (ok : ∀ z, bounded z R → q*num x z ≤ p*den R z) (i : I) :
    |q*x i| ≤ R*p := by
  classical
  let v (a : ℤ) (j : I) := if j=i then a else 0
  have test (a : ℤ) (ha : |a| ≤ R) :
      q*(2*(x i*a)) ≤ p*(R^2+a^2) := by
    have b : bounded (v a) R := by
      intro j
      unfold v
      split
      · exact ha
      · simpa only [abs_zero] using hr.le
    simpa [num,den,RatioDirection.norm,v,ite_pow] using ok _ b
  have plus := test R (abs_of_pos hr).le
  have minus := test (-R) (by simpa only [abs_neg] using (abs_of_pos hr).le)
  rw [abs_le]
  constructor <;> apply le_of_mul_le_mul_left _ hr <;> linarith only [plus,minus]

/--
id: F4761
from: [I0553, I0684, F3039, F3727, F4760, E04836]
keywords: [finite box closure, canonical nearest integer, unrestricted direction]

The exact nearest response at a positive bounding scale lies in
the trial box, regardless of the number of coordinates.
-/
theorem closed (x : I → ℤ) (R p q : ℤ) (hr : 0 < R) (hp : 0 < p)
    (ok : ∀ z, bounded z R → q*num x z ≤ p*den R z) :
    bounded (code x p q) R := by
  intro i
  have box := abs_le.mp (axis x R p q hr ok i)
  have r := (RadiusCrossing.nearest (q*x i) p (code x p q i) hp).mp rfl
  rw [abs_le]
  constructor
  · by_contra! no
    have t := mul_le_mul_of_nonneg_left (show code x p q i ≤ -R-1 by omega) hp.le
    linarith only [box.1,r.2,t,hp]
  · by_contra! no
    have t := mul_le_mul_of_nonneg_left (show R+1 ≤ code x p q i by omega) hp.le
    linarith only [box.2,r.1,t,hp]

/--
id: F4762
from: [I0684, F4754, E04836]
keywords: [rational maximization, finite interval, trial direction, box extremum]

The finite trial problem has a maximizer. The conclusion uses
integer products, independently of the rational ordering in the proof.
-/
theorem finite (x : I → ℤ) (R : ℤ) (hr : 0 < R) :
    ∃ h, bounded h R ∧
      ∀ z, bounded z R → den R h*num x z ≤ num x h*den R z := by
  classical
  let S := Fintype.piFinset (fun _ : I => Icc (-R) R)
  have mem (z : I → ℤ) : z ∈ S ↔ bounded z R := by
    simp only [S,Fintype.mem_piFinset,mem_Icc,bounded,abs_le]
  let f (z : I → ℤ) := (num x z : ℚ)/(den R z : ℚ)
  have ne : S.Nonempty := ⟨fun _ => 0,(mem _).mpr (fun _ => by simp; omega)⟩
  obtain ⟨h,hh,maxi⟩ := exists_max_image S f ne
  refine ⟨h,(mem _).mp hh,fun z hz => ?_⟩
  have hp (a : I → ℤ) : 0 < (den R a : ℚ) := by exact_mod_cast positive R a hr
  have v := (div_le_div_iff₀ (hp z) (hp h)).mp (maxi z ((mem _).mpr hz))
  rw [mul_comm (den R h)]
  exact_mod_cast v

/--
id: F4763
from: [I0684, F4754, F4755, F4759, F4760, F4761, F4762, E04688, E04836]
keywords: [unbounded integer code, existence, canonical solution, nonzero input, RMS normalization]

A maximizer on the trial box supplies a positive scale at which
the unrestricted nearest response itself certifies the ratio.
-/
theorem existsCert (x : I → ℤ) (R : ℤ) (hr : 0 < R) (nz : ∃ i, x i ≠ 0) :
    ∃ h p q, cert x h R p q := by
  obtain ⟨z,_,ok⟩ := finite x R hr
  let p := num x z
  let q := den R z
  have pq : 0 < q := positive R z hr
  have pp : 0 < p := by
    obtain ⟨i,hi⟩ := nz
    have w := (abs_pos.mpr (mul_ne_zero pq.ne' hi)).trans_le (axis x R p q hr ok i)
    exact pos_of_mul_pos_right w hr.le
  let h := code x p q
  have lo : 0 ≤ q*num x h-p*den R h := by
    have hy := maximize x z R p q pp
    rw [show q*num x z-p*den R z=0 by unfold p q; ring] at hy
    exact hy
  exact ⟨h,p,q,pp,pq,le_antisymm (ok h (closed x R p q hr pp ok)) (sub_nonneg.mp lo),rfl⟩

/--
id: F4764
from: [I0684, F4756, F4759, F4761, F4763, E04836]
keywords: [well-defined direction, unique code, exact radius box, stabilized input]

For every nonzero row there is exactly one admitted integer
direction. Every certificate lies in the original radius box.
-/
theorem canonical (x : I → ℤ) (R : ℤ) (hr : 0 < R) (nz : ∃ i, x i ≠ 0) :
    (∃! h, ∃ p q, cert x h R p q) ∧ ∀ h p q, cert x h R p q → bounded h R := by
  constructor
  · obtain ⟨h,p,q,c⟩ := existsCert x R hr nz
    refine ⟨h,⟨p,q,c⟩,?_⟩
    rintro k ⟨a,b,other⟩
    exact (RatioDirection.unique _ _ _ _ _ _ _ _ hr other c).2
  · intro h p q c
    rw [← c.2.2.2]
    exact closed _ _ _ _ hr c.1 (fun z _ => upper _ _ _ _ _ c z)

end Akita.RatioBox
