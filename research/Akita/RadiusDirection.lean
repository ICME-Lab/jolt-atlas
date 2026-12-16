import Akita.RadiusDigits
import Akita.WindowEnvelope

/-! I0448. A comparison with the real normalized augmented direction,
including both neighboring grid points and the discrete stopping rule. -/
namespace Akita.RadiusDirection
open Finset RadiusCrossing DeltaEnergy
noncomputable section

/--
id: F3052
from: [I0448, F3046, E03170]
keywords: [radius deficit, integer pivot, tight energy]

A largest possible pivot already accounts for enough energy.
For any smaller pivot the single-step estimate improves by two. -/
theorem tight (x : I → ℤ) (t : ℕ) (he : epsMin ≤ x 128) (a : pass x t) :
    RadiusCrossing.budget-46338 ≤ energy x t := by
  obtain ⟨_,e,b⟩ := deficit x t he a
  let z := code x t (pivot t)
  let y := code x (t+1) (pivot t)
  have h : z^2 ≤ energy x t :=
    single_le_sum (f:=fun i => (code x t i)^2) (fun _ _ => sq_nonneg _) (mem_univ (pivot t))
  have s : y^2=z^2+2*|z|+1 := by
    change |y|=|z|+1 at b
    calc
      _ = |y|^2 := (sq_abs _).symm
      _ = |z|^2+2*|z|+1 := by rw [b]; ring
      _ = _ := by rw [sq_abs]
  change energy x (t+1) = energy x t - z^2 + y^2 at e
  have next := a.2.2
  by_contra! bad
  have large : (23170:ℤ) ≤ |z| := by omega
  have v := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 23170) large 2
  rw [sq_abs] at v
  unfold RadiusCrossing.budget at bad
  omega

/--
id: F3053
from: [I0448, F3039, F3041, E03162]
keywords: [coordinate error, adjacent divisors, Young inequality, quantization]

Measure both kinds of residual at the larger divisor. The cost of a
one-step change is charged against the actual squared code magnitude. -/
theorem coordinate (x D d z : ℤ) (hd : 0 < d) (side : d=D ∨ d=D-65535)
    (a : rn x d=z) :
    16*(x-D*z)^2 ≤ 5*D^2+80*65535^2*z^2 := by
  have p := (nearest x d z hd).mp a
  have m : 0 ≤ (D-2*(x-d*z))*(D+2*(x-d*z)) :=
    mul_nonneg (by omega) (by omega)
  have s := sq_nonneg (x-d*z-4*((d-D)*z))
  have l : ((d-D)*z)^2 ≤ 65535^2*z^2 := by
    rcases side with rfl|u
    · simp [sq_nonneg]
    · rw [u]; exact le_of_eq (by ring)
  linarith only [m,s,l]

/--
id: F3054
from: [I0448, F3041, F3044, F3053, E03162]
keywords: [RMS normalization, squared residual, integer budget]

The total squared discrepancy from the common-scale input is below
46 after dividing by the square of the large divisor. -/
theorem total (x : I → ℤ) (t : ℕ) (he : epsMin ≤ x 128) (a : pass x t) :
    0 < divAt t 128 ∧
    (∑ i, (x i - divAt t 128 * code x t i)^2) ≤ 46*(divAt t 128)^2 := by
  have h := (room x t a.1.le he a.2.1).1
  have per (i : I) := coordinate (x i) (divAt t 128) (divAt t i) (code x t i)
    (lt_of_lt_of_le (by decide) (grid t a.1.le i).1) (grid t a.1.le i).2.2.2.1 rfl
  have s := sum_le_sum (s:=univ) (fun i _ => per i)
  rw [← mul_sum,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,← mul_sum] at s
  have m := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 1540000000) h.le 2
  have w := a.2.1
  unfold energy RadiusCrossing.budget at w
  norm_num at s
  exact ⟨by omega,by linarith only [s,m,w]⟩

/--
id: F3055
from: [I0448, F2694, F2825, E03162]
keywords: [angle, normalization error, radial projection, exact distance]

Separate a radial discrepancy exactly, retaining the square that can
be discarded when bounding directional error. -/
theorem radial {J : Type*} [Fintype J] (u z : J → ℝ) (a R r : ℝ)
    (hu : DeltaEnergy.sq u=1) (hz : DeltaEnergy.sq z=r^2) :
    a*DeltaEnergy.sq (z-scale R u) + R*(a-r)^2 =
      R*DeltaEnergy.sq (z-scale a u) + a*(R-r)^2 := by
  have eq (b : ℝ) : DeltaEnergy.sq (z-scale b u) =
      r^2-2*b*(∑ i, z i*u i)+b^2 := by
    conv => rhs; rw [← hz,show b^2=b^2*DeltaEnergy.sq u by rw [hu,mul_one]]
    simp only [DeltaEnergy.sq,Pi.sub_apply,scale,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [eq,eq]; ring

/--
id: F3056
from: [I0448, F2694, F2863, F3052, F3054, F3055, E03162, E03170]
keywords: [normalized vector, unit direction, energy deficit, Q11]

Under the two proven squared bounds the target direction and the
integer code differ in Euclidean norm by less than seven. -/
theorem close (v z : I → ℝ)
    (hz : 536870912-46338 ≤ DeltaEnergy.sq z ∧ DeltaEnergy.sq z ≤ 536870912)
    (h : DeltaEnergy.sq (v-z) ≤ 46) :
    0 < Real.sqrt (DeltaEnergy.sq v) ∧
    DeltaEnergy.sq (z-scale (Real.sqrt 536870912 / Real.sqrt (DeltaEnergy.sq v)) v) < 49 := by
  let a := Real.sqrt (DeltaEnergy.sq v)
  let R := Real.sqrt 536870912
  let r := Real.sqrt (DeltaEnergy.sq z)
  have ap : 0 ≤ a := Real.sqrt_nonneg _
  have rp : 0 ≤ r := Real.sqrt_nonneg _
  have Rp : 0 ≤ R := Real.sqrt_nonneg _
  have aa : a^2=DeltaEnergy.sq v := Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  have rr : r^2=DeltaEnergy.sq z := Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  have RR : R^2=536870912 := Real.sq_sqrt (by norm_num)
  have b := DeltaForgetting.triangle v (v-z) a 7 ap (by norm_num) aa.ge
    (h.trans (by norm_num))
  rw [sub_sub_cancel] at b
  have ma : 23000 < a := by nlinarith only [ap,b,hz.1]
  have mR : 23170 ≤ R ∧ R ≤ 23171 := by constructor <;> nlinarith only [RR,Rp]
  have mr : 23169 ≤ r ∧ r ≤ R := by constructor <;> nlinarith only [rr,rp,hz.1,hz.2,RR,Rp]
  have near : (R-r)^2 ≤ 1 := by
    have lo : R-r ≤ 1 := by
      by_contra! bad
      have m := mul_le_mul_of_nonneg_right bad.le (show 0 ≤ R+r by linarith)
      linarith only [m,RR,rr,mR.1,mr.1,hz.1]
    nlinarith only [lo,mr.2]
  have pos : 0 < a := by linarith
  let u := scale (1/a) v
  have unit : DeltaEnergy.sq u=1 := by
    unfold u
    rw [WindowEnvelope.scaled,← aa]
    field_simp
  have sz (d : ℝ) : scale d u=scale (d/a) v := by
    funext i; simp only [scale,u]; ring
  have p := radial u z a R r unit rr.symm
  rw [sz,sz,div_self pos.ne',show scale 1 v=v by funext i; simp [scale]] at p
  have hh : DeltaEnergy.sq (z-v) ≤ 46 := by
    rw [show z-v=-(v-z) by abel]
    simpa only [DeltaEnergy.sq,Pi.neg_apply,neg_sq] using h
  refine ⟨pos,?_⟩
  change DeltaEnergy.sq (z-scale (R/a) v) < 49
  apply lt_of_mul_lt_mul_left _ ap
  linarith only [p,ma,mR.2,mul_nonneg Rp (sq_nonneg (a-r)),mul_le_mul_of_nonneg_left hh Rp,
    mul_le_mul_of_nonneg_left near ap]

/--
id: F3057
from: [I0448, F2863, F3044, F3046, F3052, F3054, F3056, E03162, E03170]
keywords: [RMSNorm, angular error, discrete normalization, real direction]

For the output of the crossing, normalizing the real augmented vector
to the target radius changes it by less than seven codes in norm. -/
theorem normalized (x : I → ℤ) (t : ℕ) (he : epsMin ≤ x 128) (a : pass x t) :
    DeltaEnergy.sq ((fun i => (code x t i : ℝ)) -
      scale (Real.sqrt 536870912 / Real.sqrt (DeltaEnergy.sq (fun i => (x i:ℝ))))
        (fun i => (x i : ℝ))) < 49 := by
  let D : ℝ := divAt t 128
  let X : I → ℝ := fun i => x i
  let Z : I → ℝ := fun i => code x t i
  have n := total x t he a
  have p : 0 < D := by unfold D; exact_mod_cast n.1
  have hz : 536870912-46338 ≤ DeltaEnergy.sq Z ∧ DeltaEnergy.sq Z ≤ 536870912 := by
    have g := And.intro (tight x t he a) a.2.1
    unfold energy RadiusCrossing.budget at g
    norm_num at g
    unfold DeltaEnergy.sq Z
    exact_mod_cast g
  let v := scale (1/D) X
  have hv : DeltaEnergy.sq (v-Z) ≤ 46 := by
    have e : (∑ i, (X i-D*Z i)^2) ≤ 46*D^2 := by
      unfold X D Z
      exact_mod_cast n.2
    have eq : v-Z=scale (1/D) (fun i => X i-D*Z i) := by
      funext i
      simp only [scale,v,Pi.sub_apply]
      field_simp
    rw [eq,WindowEnvelope.scaled]
    unfold DeltaEnergy.sq
    field_simp
    linarith only [e]
  have ok := (close v Z hz hv).2
  have a0 : 0 ≤ 1/D := by positivity
  unfold v at ok
  rw [WindowEnvelope.scaled,Real.sqrt_mul (sq_nonneg _),Real.sqrt_sq a0] at ok
  have eq : scale (Real.sqrt 536870912 / (1/D * Real.sqrt (DeltaEnergy.sq X))) (scale (1/D) X) =
      scale (Real.sqrt 536870912 / Real.sqrt (DeltaEnergy.sq X)) X := by
    funext i; simp only [scale]; field_simp
  rw [eq] at ok
  exact ok

end
end Akita.RadiusDirection
