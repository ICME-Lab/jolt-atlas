import Akita.RayApproach

/-! I0707. Perturbation of a nearest integer on a separated set. -/
namespace Akita.SeparatedLoss
open Finset RatioDirection RatioScale
variable {I : Type} [Fintype I]

/--
id: F5170
from: [I0685, I0707, F4778, E05028]
keywords: [separated alphabet, relative loss, half radius, perturbation]

A point within half the separation plus a margin has a relative
error bound against every other point. The distances can also agree.
-/
theorem separation (A B d u : ℝ) (hu : 0≤u) (ud : u≤d)
    (ha : 0≤A) (hb : 0≤B) (gap : A=B ∨ 1≤A+B) (cap : 2*d*A≤d+u) :
    (d-u)^2*A^2≤(d+u)^2*B^2 := by
  rw [← mul_pow,← mul_pow]
  apply pow_le_pow_left₀ (mul_nonneg (sub_nonneg.mpr ud) ha)
  rcases gap with e|g
  · rw [e]
    exact mul_le_mul_of_nonneg_right (by linarith only [hu]) hb
  · linarith only [cap,mul_le_mul_of_nonneg_left g (by linarith only [hu,ud] : 0≤d+u)]

/--
id: F5171
from: [I0685, I0707, F3039, F5170, E05028]
keywords: [integer lattice, unit separation, relative error, scalar comparator]

No division by a comparator loss is required, including on exact cells.
-/
theorem scalar (a d u : ℝ) (h z : ℤ) (hu : 0≤u) (ud : u≤d)
    (cap : 2*d*|a-h|≤d+u) :
    (d-u)^2*(a-h)^2≤(d+u)^2*(a-z)^2 := by
  have gap : |a-h|=|a-z| ∨ 1≤|a-h|+|a-z| := by
    by_cases e : h=z
    · exact .inl (by rw [e])
    right
    have sep : 1≤|h-z| := by
      rcases lt_or_gt_of_ne e with f|f
      · rw [abs_of_neg (by omega)]
        omega
      · rw [abs_of_pos (by omega)]
        omega
    have r : (1:ℝ)≤|(h:ℝ)-z| := by exact_mod_cast sep
    rw [abs_sub_comm a (h:ℝ)]
    exact r.trans (abs_sub_le _ _ _)
  simpa only [sq_abs] using
    separation _ _ _ _ hu ud (abs_nonneg _) (abs_nonneg _) gap cap

/--
id: F5172
from: [I0446, I0685, I0707, F3039, F4773, E05028]
keywords: [scale perturbation, real divisor, cell margin, half-up rounding]

The displacement budget uses only the distance to the real scale
and a coordinate bound on the intended direction.
-/
theorem margin (x h d R Δ : ℤ) (a : ℝ) (hd : 0<d)
    (near : RadiusCrossing.rn x d=h) (ha : 0<a)
    (size : |(x:ℝ)/a|≤R) (gap : |(d:ℝ)-a|≤Δ) :
    2*(d:ℝ)*|(x:ℝ)/a-h|≤d+2*R*Δ := by
  have b := (RadiusCrossing.nearest x d h hd).mp near
  have cell : |2*((x:ℝ)-d*h)|≤d := by
    exact_mod_cast (abs_le.mpr ⟨b.1,b.2.le⟩ : |2*(x-d*h)|≤d)
  have lim : |(x:ℝ)/a*(d-a)|≤R*(Δ:ℝ) := by
    rw [abs_mul]
    exact mul_le_mul size gap (abs_nonneg _) ((abs_nonneg _).trans size)
  have eq : 2*(d:ℝ)*((x:ℝ)/a-h)=2*((x:ℝ)-d*h)+2*((x:ℝ)/a*(d-a)) := by
    field_simp
    ring
  have pos : (0:ℝ)<d := by exact_mod_cast hd
  rw [← abs_of_pos (show 0<2*(d:ℝ) by positivity),← abs_mul,eq]
  apply (abs_add_le ..).trans
  rw [abs_mul (2:ℝ) ((x:ℝ)/a*(d-a)),abs_of_pos (by norm_num : (0:ℝ)<2)]
  linarith only [lim,cell]

/--
id: F5173
from: [I0685, I0707, F4773, F5171, F5172, E05028]
keywords: [overshoot, real normalization, arbitrary comparator, integer lattice]

A relative comparison around any real divisor. This side does not
use optimality of the fractional scale.
-/
theorem perturb (x h z : I → ℤ) (R d Δ : ℤ) (a : ℝ) (hr : 0<R)
    (hd : 0<d) (ha : 0<a) (rad : a^2*R^2=(RatioDirection.norm x:ℝ))
    (near : code x d 1=h) (step : 0≤Δ) (small : 2*R*Δ≤d)
    (gap : |(d:ℝ)-a|≤Δ) :
    ((d:ℝ)-2*R*Δ)^2*loss x h a≤((d:ℝ)+2*R*Δ)^2*loss x z a := by
  unfold loss
  rw [mul_sum,mul_sum]
  refine sum_le_sum fun i _ => ?_
  have sz : |(x i:ℝ)/a|≤R := by
    have e : (x i)^2≤RatioDirection.norm x :=
      single_le_sum (f:=fun j => (x j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)
    have k : (x i:ℝ)^2≤(a*R)^2 := by rw [mul_pow,rad]; exact_mod_cast e
    rw [abs_div,abs_of_pos ha,div_le_iff₀ ha,mul_comm (R:ℝ)]
    have l := sq_le_sq.mp k
    rwa [abs_of_pos (by positivity : 0<a*(R:ℝ))] at l
  have r := congrFun near i
  simp only [code,one_mul] at r
  have m := margin _ _ _ _ _ _ hd r ha sz gap
  exact scalar _ _ _ _ _ (by positivity) (by exact_mod_cast small) m

end Akita.SeparatedLoss
