import Akita.SmallNorm
import Akita.GramCap
import Akita.GroupEnergy

/-! I0501. Deterministic row switching from certified input energy. -/
namespace Akita.NormHistory
open Finset
noncomputable section
abbrev Vec := Fin 1024 → ℝ
abbrev q : ℝ := 65437

/--
id: F3389
from: [I0501, F3225, F3226, E03544, E03545]
keywords: [energy threshold, nonadjacent form, dense gain, normalizer switch]

Both integer cut points are sharp for the scalar budget.
-/
theorem thresholds :
    ((5/2:ℝ)^2*1578516837212 ≤ (48*q)^2 ∧
      (48*q)^2 < (5/2:ℝ)^2*1578516837213) ∧
    ((20495/40960:ℝ)^2*39405177363940 ≤ (48*q)^2 ∧
      (48*q)^2 < (20495/40960:ℝ)^2*39405177363941) := by
  norm_num [q]

/--
id: F3390
from: [I0501, F3225, F3226, F3229, F3389, E03545]
keywords: [split independent, slope rounding, square sum, RMSNorm]

Charge the approximation to the norm of the actual X, without reading
a canonical digit.
-/
theorem plain (x a v : Vec) (e : ℝ)
    (ok : e^2*(∑ i, x i ^ 2) ≤ (48*q)^2)
    (coeff : ∀ i, |x i*a i-q*v i| ≤ |x i| * e) :
    ∑ i, (x i*a i-q*v i)^2 ≤ (48*q)^2 := by
  refine le_trans ?_ ok
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  have h := pow_le_pow_left₀ (abs_nonneg _) (coeff i) 2
  rw [sq_abs,mul_pow,sq_abs] at h
  exact h.trans_eq (mul_comm _ _)

/--
id: F3391
from: [I0501, F3227, F3228, F3386, F3388, E03545]
keywords: [offset correction, row error budget, high energy]

Use the same pre-rounding budget in the canonical branch.
-/
theorem corrected (n v : Vec)
    (ok : ∀ i, |n i-q*v i| ≤ 32768*(5/2)+1/2) :
    ∑ i, (n i-q*v i)^2 ≤ (48*q)^2 := by
  calc
    _ ≤ ∑ _i : Fin 1024, (32768*(5/2)+1/2:ℝ)^2 := by
      apply sum_le_sum
      intro i _
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (ok i) 2
    _ ≤ _ := by norm_num [q]

/--
id: F3392
from: [I0501, F3229, F3230, F3232, F3233, F3390, F3391, E03545]
keywords: [causal bound, weak division, pre-quotient, signed projection]

Before extracting Y the row error budget alone supplies the required
integer numerator cap at every coordinate.
-/
theorem causal (n v : Vec) (ok : ∑ i, (n i-q*v i)^2 ≤ (48*q)^2)
    (target : ∀ i, |v i| ≤ 32*196608) (i : Fin 1024) :
    |n i| < 420000000000 := by
  have h := (single_le_sum (f:=fun j => (n j-q*v j)^2)
    (fun _ _ => sq_nonneg _) (mem_univ i)).trans ok
  rw [← sq_abs (n i-q*v i)] at h
  have a := (sq_le_sq₀ (abs_nonneg _) (by norm_num [q] : 0 ≤ 48*q)).mp h
  have t := target i
  unfold q at a
  rw [abs_le] at a t
  rw [abs_lt]
  constructor <;> linarith

/--
id: F3393
from: [I0501, F3228, F3252, F3271, F3273, F3390, F3391, F3392, E03545]
keywords: [Gram error, Euclidean norm, integer rounding, 64 units]

Only the norm of the error has to fit the downstream head budget.
The per-site 1.753 bound is not required in the plain branch.
-/
theorem downstream (n v y : Vec) (a : ∑ i, (n i-q*v i)^2 ≤ (48*q)^2)
    (b : ∀ i, |q*y i-n i| ≤ 32718) :
    DeltaEnergy.sq (fun i => y i-v i) ≤ 64^2 := by
  have h : (3*q^2)*DeltaEnergy.sq (fun i => y i-v i) ≤
      4*(∑ i, (n i-q*v i)^2)+∑ _i : Fin 1024, (12*32718^2:ℝ) := by
    unfold DeltaEnergy.sq
    rw [mul_sum,mul_sum,← sum_add_distrib]
    apply sum_le_sum
    intro i _
    have w := pow_le_pow_left₀ (abs_nonneg _) (b i) 2
    rw [sq_abs] at w
    linarith [sq_nonneg ((n i-q*v i)-3*(q*y i-n i))]
  norm_num [q] at h a
  linarith

end
end Akita.NormHistory
