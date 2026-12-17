import Akita.DirectQuery
import Akita.DeltaForgetting

/-! I0608 and I0609. Deterministic errors relative to the continuous
normalization on the same input, allowing a rounded stabilizer. -/
namespace Akita.DirectionDistance
open Finset SquaredRadius RegisteredRow WideDirection
variable {n : ℕ}

/--
id: F4119
from: [I0608, I0609, F3515, F4016, F4087, F4104, F4106, E04306]
keywords: [squared radius, radial distortion, stabilizer rounding, strict predecessor]

An internal certificate covers the complete interval of stabilizers
within half a unit of the one used in the integer comparisons.
-/
theorem bracket (r : Certificate n) (inner : r.p.a ≠ 0)
    (big : 65536*(n:ℤ) ≤ r.A) :
    2*(16383*r.p.d)^2*r.A ≤ 16384^2*(2*(energy r.x+r.E)-1) ∧
    16384^2*(2*(energy r.x+r.E)+1) ≤ 2*(16385*r.p.d)^2*r.A := by
  obtain ⟨gap,b,be⟩ := (DirectionExists.prior r.p).resolve_left inner
  obtain ⟨pd,_,pa,ad,_⟩ := grid r.p
  obtain ⟨_,_,_,_,ok,first⟩ := exactDirection r
  have low := first b (by rw [be]; exact ad)
  rw [be] at low
  have en : 0 ≤ energy (err r.x (SquaredRadius.round r.x r.p.a) r.p.a) :=
    sum_nonneg fun _ _ => sq_nonneg _
  have ha : 0 < r.A := r.radius
  have bd : (16383*r.p.d)^2 ≤ (16384*r.p.a)^2 :=
    pow_le_pow_left₀ (by omega) (by omega) 2
  unfold level score at low ok
  have lb : 1 ≤ energy r.x+r.E-r.p.a^2*r.A := by omega
  have d2 : 65536^2 ≤ r.p.d^2 := pow_le_pow_left₀ (by decide) pd 2
  have unit : 65536^2 ≤ r.p.d^2*r.A := d2.trans (by
    exact le_mul_of_one_le_right (sq_nonneg _) (by omega))
  have hi := mul_le_mul_of_nonneg_left big (sq_nonneg r.p.d)
  constructor
  · linarith only [lb,mul_le_mul_of_nonneg_right bd ha.le]
  · linarith only [ok,loss r.x r.p.d (by omega),hi,unit]

/--
id: F4120
from: [I0608, I0609, F4016, F4119, E04306]
keywords: [radial distortion, real amplitude, stabilized normalization, nearest integer]

Use any positive square roots of the real energy and the
target squared radius. Neither is needed in the integer verifier.
-/
theorem amplitude (r : Certificate n) (inner : r.p.a ≠ 0)
    (big : 65536*(n:ℤ) ≤ r.A) (b R : ℝ) (pb : 0 < b) (pr : 0 < R)
    (eb : |b^2 - ((energy r.x+r.E:ℤ):ℝ)| ≤ 1/2) (er : R^2 = r.A) :
    |R-b/r.p.d| ≤ R/16384 := by
  obtain ⟨lo,hi⟩ := bracket r inner big
  have pd : (0:ℝ) < r.p.d := by
    exact_mod_cast (show 0 < r.p.d by have := (grid r.p).1; omega)
  have l : 2*(16383*(r.p.d:ℝ))^2*r.A ≤ 16384^2*(2*((energy r.x+r.E:ℤ):ℝ)-1) := by
    exact_mod_cast lo
  have u : 16384^2*(2*((energy r.x+r.E:ℤ):ℝ)+1) ≤ 2*(16385*(r.p.d:ℝ))^2*r.A := by
    exact_mod_cast hi
  rw [← er] at l u
  rw [abs_le] at eb ⊢
  have lower : 16383*r.p.d*R ≤ 16384*b := by
    apply le_of_sq_le_sq _ (by positivity)
    linarith only [l,eb.1]
  have upper : 16384*b ≤ 16385*r.p.d*R := by
    apply le_of_sq_le_sq _ (by positivity)
    linarith only [u,eb.2]
  constructor <;> field_simp <;> linarith only [lower,upper]

/--
id: F4121
from: [I0608, I0609, F2694, F3516, F4016, F4087, F4104, F4120, E04306]
keywords: [RMSNorm, direction error, nonsquare width, normalized precision, fixed point]

With R² = n k² the Euclidean distance of the divided codes is
the RMS error in physical units. The reference may include an
unrepresented nonnegative stabilizer inside its squared length b².
-/
theorem physical (r : Certificate n) (inner : r.p.a ≠ 0) (k : ℤ) (hk : 256 ≤ k)
    (rad : r.A = n*k^2) (b R : ℝ) (pb : 0 < b) (pr : 0 < R)
    (eb : |b^2 - ((energy r.x+r.E:ℤ):ℝ)| ≤ 1/2) (er : R^2 = r.A)
    (st : (energy r.x:ℝ) ≤ b^2) :
    ∑ i, ((r.h i:ℝ)/R-(r.x i:ℝ)/b)^2 ≤ (1/(2*(k:ℝ))+1/16384)^2 := by
  have pd : 0 < r.p.d := by have := (grid r.p).1; omega
  have dp : (0:ℝ) < r.p.d := by exact_mod_cast pd
  have kp : (0:ℝ) < k := by exact_mod_cast (show 0 < k by omega)
  have big : 65536*(n:ℤ) ≤ r.A := by
    rw [rad,mul_comm 65536]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 256) hk 2)
      (by positivity)
  have a := amplitude r inner big b R pb pr eb er
  have e : R^2 = (n:ℝ)*(k:ℝ)^2 := by rw [er,rad]; push_cast; rfl
  let v i := ((r.h i:ℝ)-(r.x i:ℝ)/r.p.d)/R
  let w i := (R-b/r.p.d)*(r.x i:ℝ)/(b*R)
  have h1 : DeltaEnergy.sq v ≤ (1/(2*(k:ℝ)))^2 := by
    have eq : DeltaEnergy.sq v =
        (energy (err r.x r.h r.p.d):ℝ)/((r.p.d:ℝ)^2*R^2) := by
      unfold DeltaEnergy.sq energy
      push_cast
      rw [sum_div]
      apply sum_congr rfl
      intro i _
      dsimp [v,err]
      push_cast
      field_simp
      ring
    have l := loss r.x r.p.d pd
    rw [(exactDirection r).1] at l
    have L : 4*(energy (err r.x r.h r.p.d):ℝ) ≤ n*(r.p.d:ℝ)^2 := by exact_mod_cast l
    rw [eq]
    field_simp
    rw [e]
    linarith only [mul_le_mul_of_nonneg_right L (sq_nonneg (k:ℝ))]
  have h2 : DeltaEnergy.sq w ≤ (1/16384:ℝ)^2 := by
    have ab := pow_le_pow_left₀ (abs_nonneg _) a 2
    rw [sq_abs] at ab
    have eq : DeltaEnergy.sq w =
        (R-b/r.p.d)^2*(energy r.x:ℝ)/(b*R)^2 := by
      simp only [DeltaEnergy.sq,w,div_pow,mul_pow,energy,Int.cast_sum,
        Int.cast_pow,← sum_div,← mul_sum]
    rw [eq]
    apply (div_le_iff₀ (by positivity)).mpr
    apply (mul_le_mul ab st (by unfold energy; positivity) (sq_nonneg _)).trans
    exact le_of_eq (by ring)
  have all := DeltaForgetting.triangle v w _ _ (by positivity) (by norm_num) h1 h2
  apply le_trans (le_of_eq _) all
  apply sum_congr rfl
  intro i _
  simp only [Pi.sub_apply,v,w]
  field_simp
  ring

/--
id: F4122
from: [I0609, F3055, E04306]
keywords: [stabilized direction, query rounding, radial loss, exact distance]

Compare any two inputs at a common stabilizer E. The two lengths
can be different, and the correction persists even for parallel reads.
-/
theorem compare {I : Type*} [Fintype I] (x y : I → ℝ) (a b E : ℝ)
    (pa : 0 < a) (pb : 0 < b)
    (xa : ∑ i, x i^2 = a^2-E) (yb : ∑ i, y i^2 = b^2-E) :
    a*b*∑ i, (x i/a-y i/b)^2 + (a-b)^2*(1+E/(a*b)) = ∑ i, (x i-y i)^2 := by
  have diff : ∑ i, (x i-y i)^2 - a*b*∑ i, (x i/a-y i/b)^2 =
      (1-b/a)*∑ i, x i^2 + (1-a/b)*∑ i, y i^2 := by
    simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    field_simp
    ring
  rw [xa,yb] at diff
  rw [sub_eq_iff_eq_add'.mp diff]
  field_simp
  ring

end Akita.DirectionDistance
