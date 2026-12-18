import Akita.NearRatio
import Akita.RegisteredQuadratic

/-! I0696. Use the registered quadratic bound before assuming any
rounding relation. The source and the projection may be signed. -/
namespace Akita.NearProjection
open Finset RatioDirection
open HeadCover (dot)
variable {I : Type} [Fintype I]

/--
id: F4908
from: [I0454, I0658, I0659, I0660, I0684, I0696, F3098, F3099, F3100, F4515, F4765, E04912, E04913, E04914]
keywords: [reflection, signed projection, rational representative, scaled residual, Buzano inequality]

Center any projection of bx−ah at a linear combination of
two smaller projections. Only the upper bound B is needed.
-/
theorem centered (x h g : I → ℤ) (R a b B E : ℤ) (hs : RatioDirection.norm h ≤ B)
    (eq : E=b*num x h-a*den R h) :
    (den R h*(b*dot x g-a*dot h g)-
      (b*(den R h-B)*dot x g+E*dot h g))^2 ≤
      b^2 * (B^2 * RatioDirection.norm x * RatioDirection.norm g) := by
  have comm : num x h = 2*dot h x := by
    exact congrArg ((2:ℤ)*·) (sum_congr rfl fun i _ => mul_comm (x i) (h i))
  rw [show den R h*(b*dot x g-a*dot h g)-(b*(den R h-B)*dot x g+E*dot h g)=
      -b*(2*(dot h x*dot h g)-B*dot x g) by rw [eq,comm]; ring,mul_pow,neg_sq]
  exact mul_le_mul_of_nonneg_left (RegisteredQuadratic.center h x g B hs) (sq_nonneg b)

/--
id: F4909
from: [I0659, I0660, I0684, I0696, F4507, F4908, E04914]
keywords: [coordinate projection, signed residual, direction energy, standard basis]

Choosing the actual direction energy and a coordinate projection
eliminates all products between the direction and the source
except for their total inner product.
-/
theorem coordinate (x h : I → ℤ) (R a b E : ℤ) (i : I)
    (eq : E=b*num x h-a*den R h) :
    (den R h*(b*x i-a*h i)-(b*R^2*x i+E*h i))^2 ≤
      b^2 * (RatioDirection.norm h^2 * RatioDirection.norm x) := by
  classical
  let g : I → ℤ := fun j => if j=i then 1 else 0
  have basis (z : I → ℤ) : dot z g=z i := by simp [dot,g]
  have unit : RatioDirection.norm g=1 := by simp [RatioDirection.norm,g,ite_pow]
  have u := centered x h g R a b _ E le_rfl eq
  rw [basis,basis,unit,mul_one,show den R h-RatioDirection.norm h=R^2 by simp [den]] at u
  exact u

/--
id: F4910
from: [I0659, I0684, I0696, F4909, E04912, E04913, E04914]
keywords: [preliminary bound, unknown rounding, local lift, inner product, integer center]

The residual at an untrusted position is small after the two
global checks. No input has been multiplied by a field inverse.
-/
theorem limit (x h : I → ℤ) (R a b E J U H T : ℤ) (i : I) (hb : 0 < b)
    (hu : 0 ≤ U) (eq : E=b*num x h-a*den R h)
    (en : RatioDirection.norm x ≤ U^2) (src : |x i| ≤ J)
    (cap : |h i| ≤ H) (err : |E| ≤ T) :
    den R h*|b*x i-a*h i| ≤ b*R^2*J+T*H+b*RatioDirection.norm h*U := by
  have s : 0 ≤ RatioDirection.norm h := sum_nonneg fun _ _ => sq_nonneg _
  have d : 0 ≤ den R h := add_nonneg (sq_nonneg _) s
  have q := (coordinate x h R a b E i eq).trans
    (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left en (sq_nonneg (RatioDirection.norm h))) (sq_nonneg b))
  rw [← mul_pow,← mul_pow,sq_le_sq,
    abs_of_nonneg (mul_nonneg hb.le (mul_nonneg s hu))] at q
  let y := den R h*(b*x i-a*h i)
  let t := b*R^2*x i+E*h i
  have ts : |t| ≤ b*R^2*J+T*H := by
    apply (abs_add_le _ _).trans
    rw [abs_mul,abs_of_nonneg (mul_nonneg hb.le (sq_nonneg _)),abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left src (mul_nonneg hb.le (sq_nonneg _)))
      (mul_le_mul err cap (abs_nonneg _) ((abs_nonneg _).trans err))
  rw [← abs_of_nonneg d,← abs_mul,mul_assoc b (RatioDirection.norm h)]
  exact (show |y| ≤ |t|+|y-t| by
    have bd := abs_add_le t (y-t)
    rw [add_comm t,sub_add_cancel] at bd
    exact bd).trans (add_le_add ts q)

/--
id: F4911
from: [I0691, I0696, F4840, E04911]
keywords: [source box, direction bound, row energy, uniform alphabet]

The same crude bound is valid on either alphabet without using
the relation of the two rows.
-/
theorem box (x : I → ℤ) (J : ℤ) (src : ∀ i, |x i| ≤ J) :
    RatioDirection.norm x ≤ Fintype.card I * J^2 := by
  simpa [RatioDirection.norm] using (sum_le_sum (s:=univ) (fun i _ =>
    (sq_le_sq.mpr ((src i).trans (le_abs_self _)) : (x i)^2 ≤ J^2)))

end Akita.NearProjection
