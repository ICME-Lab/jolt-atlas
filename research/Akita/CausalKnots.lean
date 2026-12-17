import Akita.DirectionGrid
import Akita.CubicRead

/-! I0547. Public causal groups use one value and one slope at each knot. -/
namespace Akita.CausalKnots
open Finset Polynomial
noncomputable section
variable {I J T R : Type*} [Fintype I] [Fintype J] [Fintype T] [CommRing R]

def group [DecidableEq J] (a : I → J) (w : I → R) (j : J) :=
  ∑ i, if a i = j then w i else 0

/--
id: F3680
from: [I0547, F3090, F3091, E03835]
keywords: [public assignment, grouped projection, causal anchor, adjoint]

A public grouping moves a single projected weight to each original position.
-/
theorem pull [DecidableEq J] (a : I → J) (w : I → R) (p : J → R) :
    ∑ j, group a w j * p j = ∑ i, w i * p (a i) := by
  simp only [group,sum_mul,ite_mul,zero_mul]
  rw [sum_comm]
  simp

/--
id: F3681
from: [I0547, F3680, E03835]
keywords: [piecewise affine, SwiGLU, position groups, shared knot, public masks]

The entire projected update of one channel uses two numbers per group,
even with a different correction and Up product at every position.
-/
theorem knots [DecidableEq J] (a : I → J) (u d : I → R) (V S : J → R) :
    (∑ i, u i*(V (a i)+d i*S (a i))) =
      ∑ j, (group a u j * V j + group a (fun i => u i*d i) j * S j) := by
  rw [sum_add_distrib,pull,pull,←sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F3682
from: [I0547, F1801, F3681, E03827, E03835]
keywords: [two columns, membership guard, linear correction, coefficient extraction]

One cubic polynomial with a constant guard selects the two desired columns.
-/
theorem message (m n v s : R) :
    ((C 1+X*(C m+X*C n))*(C s+X*C v)).coeff 2 = m*v+n*s := by
  rw [add_mul,mul_assoc X,coeff_add,coeff_X_mul]
  norm_num [coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
    sum_range_succ,coeff_add,coeff_X_mul,coeff_C,coeff_one,coeff_X]

/--
id: F3683
from: [I0547, F3680, E03835]
keywords: [duplicate subset, affine gate, group direction, quadratic reduction]

Only repeated positions contribute to the correction at the endpoint.
All coefficients precede the final product check.
-/
theorem repeatOnly [DecidableEq I] (a : I → I) (v : I → R) (u g : I → R) :
    ∑ j, group a (fun i => u i*(g i-g (a i))) j*v j =
      ∑ i ∈ univ.filter (fun i => a i ≠ i), (u i*(g i-g (a i)))*v (a i) := by
  rw [pull,sum_filter]
  refine sum_congr rfl fun i _ => ?_
  by_cases h : a i = i <;> simp [h]

/--
id: F3684
from: [I0547, F3683, E03835]
keywords: [contracted input, weight matrix, duplicate correction, Akita opening]

The Gate difference at any endpoint uses the same model column against
one contracted input difference.
-/
theorem difference (a : I → I) (H : I → T → R) (w : T → R) (v : I → R) :
    (∑ i, v i*((∑ k, H i k*w k)-(∑ k, H (a i) k*w k))) =
      ∑ k, (∑ i, v i*(H i k-H (a i) k))*w k := by
  simp only [←sum_sub_distrib,mul_sum,sum_mul,sub_mul,mul_assoc]
  rw [sum_comm]

/--
id: F3685
from: [I0547, F3577, E03826, E03827]
keywords: [two variables, digit table, knot correction, value and slope]

For a polynomial displacement, multiplying the two affine columns in
a second variable leaves exactly the desired expression at degree one.
-/
theorem tangent (a d s v : R[X]) (L : ℕ) (hv : v.natDegree ≤ L) :
    (((1+ C (X*a)*(1+X*C d))*(C s+X*C v)).coeff 1).coeff (L+1) =
        (a*(v+d*s)).coeff L := by
  have h : ((1+ C (X*a)*(1+X*C d))*(C s+X*C v)).coeff 1 =
      v+X*(a*(v+d*s)) := by
    norm_num [coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
      sum_range_succ,coeff_add,coeff_X_mul,coeff_C,coeff_one,coeff_X]
    ring
  rw [h,coeff_add,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le hv),zero_add,coeff_X_mul]

/--
id: F3686
from: [I0547, I0459, E03836, E03837]
keywords: [oracle slope, least squares, calibration, causality diagnostic]

The future-informed scalar least squares solution has the following
advantage identity on a single group. It is only a diagnostic.
-/
theorem oracle (x y : I → ℝ) (a b : ℝ)
    (normal : ∑ i, x i*(y i-a*x i) = 0) :
    (∑ i, (y i-b*x i)^2) =
      (∑ i, (y i-a*x i)^2)+(b-a)^2*∑ i, (x i)^2 := by
  have t : (∑ i, (y i-b*x i)^2) =
      (∑ i, (y i-a*x i)^2)+(b-a)^2*∑ i, (x i)^2 -
      2*(b-a)*(∑ i, x i*(y i-a*x i)) := by
    simp only [mul_sum,←sum_add_distrib,←sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  simpa only [normal,mul_zero,sub_zero] using t

end
end Akita.CausalKnots
