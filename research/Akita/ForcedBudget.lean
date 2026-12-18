import Akita.JumpPrice

/-! I0712. A necessary condition for every coordinate to change
at the lower trial, independent of the channel distribution. -/
namespace Akita.ForcedBudget
open RatioDirection RatioBracket RatioAngle KeepPrice Finset
open RadiusCrossing (rn)
variable {I : Type} [Fintype I]

/--
id: F5284
from: [I0712, F5276, F5282, E05082]
keywords: [local values, total score, radius subtraction]

The only term independent of the coordinates is the radius charge.
-/
theorem total (x z : I → ℤ) (R a : ℤ) :
    score x z R a=(∑ i, value (x i) a (z i))-a*R^2 := by
  have e := diff x z (fun _ => 0) R a
  have e0 : score x (fun _ => 0) R a= -(a*R^2) := by
    simp [score,num,den,RatioDirection.norm]
  have v (i : I) : value (x i) a 0=0 := by simp [value]
  simp only [e0,cost,v,sub_zero,sub_neg_eq_add] at e
  exact eq_sub_of_add_eq e

/--
id: F5285
from: [I0705, I0712, F5128, F5132, F5278, F5282, F5284, E05079, E05082]
keywords: [all changes, mass constraint, energy constraint, adjacent directions]

If no coordinate can be retained then the chord and the mass
satisfy two simultaneous inequalities.
-/
theorem strip [Nonempty I] (x h k : I → ℤ) (R a : ℤ) (hr : 0<R) (ha : 0<a)
    (spacing : 2*R+1≤2*a) (ok : test x h k R a (a+1)) (best : code x a 1=k)
    (need : forced x h R a) :
    a*(RatioDirection.norm h+mass h)+mass h≤a*R^2 ∧
    a*R^2<(a+2)*(RatioDirection.norm h+mass h)+a%2*(mass h+Fintype.card I) := by
  have cap := bounded x h R (a+1) hr (by omega) ok.1 ok.2.1
  have price := (allNew _ _ _ _ _ ha best).mp need
  have each (i : I) :
      a*((h i)^2+|h i|)+|h i|≤value (x i) a (h i) ∧
      value (x i) a (k i)≤(a+2)*((h i)^2+|h i|)+a%2*(|h i|+1) := by
    have now : rn (x i) (a+1)=h i := by simpa [code] using congrFun ok.1 i
    have old : rn (x i) a=k i := by simpa [code] using congrFun best i
    have jump := SharpJump.bound (x i) a (a+1) R 1 ha (by omega)
      (now.symm ▸ cap i) (by simpa using spacing)
    rw [old,now] at jump
    exact JumpPrice.bounds (x i) a (h i) (k i) ha now jump (ok.2.2.trans_le (price i))
  have l := sum_le_sum (s:=univ) fun i _ => (each i).1
  have r := sum_le_sum (s:=univ) fun i _ => (each i).2
  simp only [sum_add_distrib,← mul_sum,sum_const,card_univ,nsmul_eq_mul,mul_one] at l r
  have no : score x h R a≤0 := by
    by_contra! yes
    obtain ⟨i⟩ := ‹Nonempty I›
    exact need h yes i rfl
  rw [total] at no
  have good := ok.2.2
  rw [total] at good
  exact ⟨l.trans (sub_nonpos.mp no),(sub_pos.mp good).trans_le r⟩

/--
id: F5286
from: [I0706, I0712, F5285, E05079]
keywords: [strict radius, one sided mass, zero vector, chord deficit]

The first inequality places the chord strictly below the squared
radius. A zero vector is allowed.
-/
theorem strict (h : I → ℤ) (R a : ℤ) (hr : 0<R) (ha : 0<a)
    (bd : a*(RatioDirection.norm h+mass h)+mass h≤a*R^2) :
    RatioDirection.norm h+mass h<R^2 := by
  by_contra! le
  have m : mass h≤0 := by linarith only [bd,mul_le_mul_of_nonneg_left le ha.le]
  have z (i : I) : h i=0 := by
    have b : |h i|≤mass h :=
      single_le_sum (f:=fun j => |h j|) (fun j _ => abs_nonneg _) (mem_univ i)
    exact abs_nonpos_iff.mp (b.trans m)
  simp [RatioDirection.norm,mass,z] at le
  exact hr.ne' le

/--
id: F5287
from: [I0706, I0712, F5147, F5283, F5285, F5286, E05079]
keywords: [even chord, parity threshold, sharp mass, 1024 coordinates]

At radius 8192 the strict inequality loses at least two integer
units. The adjacent chord at 255 also limits the mass.
-/
theorem cut (h : CeilingEnergy.Row) (a : ℤ)
    (strict : RatioDirection.norm h+mass h<8192^2)
    (b : a*8192^2<(a+2)*(RatioDirection.norm h+mass h)+a%2*(mass h+1024)) :
    a≤67240189 ∧ (a%2=0 → a≤67108860) := by
  by_cases neg : a<0
  · omega
  obtain ⟨t,even⟩ := JumpPrice.parity h
  have chord := EnergyChord.line h 255
  norm_num at chord
  have below : RatioDirection.norm h+mass h≤67108862 := by omega
  have cap : mass h≤261631 := by omega
  have upper := mul_le_mul_of_nonneg_left below (show 0≤a+2 by omega)
  rcases (show a%2=0 ∨ a%2=1 by omega) with e|e <;> rw [e] at b <;> omega

/--
id: F5288
from: [I0705, I0706, I0712, F4755, F5285, F5286, F5287, E05079]
keywords: [all coordinates forced, adjacent scales, parity bound, positive predecessor]

For a valid adjacent bracket, forcing all 1024 coordinates to
change requires the stated parity-dependent upper bound on a.
-/
theorem necessary (x h z : CeilingEnergy.Row) (a : ℤ) (ha : 0<a)
    (ok : test x h z 8192 a (a+1)) (need : forced x h 8192 a) :
    a≤67240189 ∧ (a%2=0 → a≤67108860) := by
  by_cases spacing : 2*8192+1≤2*a
  · let k := code x a 1
    have top : 0<score x k 8192 a := by
      have t := maximize x z 8192 a 1 ha
      have p := ok.2.2
      unfold score at p ⊢
      unfold k
      linarith only [p,t]
    obtain ⟨l,r⟩ := strip x h k 8192 a (by decide) ha spacing
      ⟨ok.1,ok.2.1,top⟩ rfl need
    exact cut h a (strict h _ _ (by decide) ha l) (by simpa using r)
  · omega

end Akita.ForcedBudget
