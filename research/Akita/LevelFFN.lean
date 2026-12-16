import Akita.LevelProduct
import Akita.VirtualSwiGLU

/-! I0533. The column message and an accuracy decomposition at fixed Gate. -/
namespace Akita.LevelFFN
open Finset Polynomial
noncomputable section
variable {I J K : Type*} [Fintype I] [Fintype J] [Fintype K]
variable {F : Type*} [Field F]

/--
id: F3581
from: [I0533, F3022, F3574, F3578, E03729, E03730]
keywords: [projected Down, projected Up, activation levels, suffix weight, coefficient extraction]

Transpose the Boolean time and output directions into the two digit factors.
No time extension of the Gate table itself is required here.
-/
theorem transpose (g : I → J → F) (u : I → J → F[X]) (d : J → K → F[X])
    (e : F → F[X]) (a : I → F) (b : K → F) (L : ℕ) :
    (∑ i, ∑ k, a i*b k * (∑ j, (u i j*d j k*e (g i j)).coeff L)) =
    ∑ i, ∑ j, ((C (a i)*u i j)*(∑ k, d j k*C (b k))*e (g i j)).coeff L := by
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_sum,sum_mul,finset_sum_coeff]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
  rw [show C (a i)*u i j*(d j k*C (b k))*e (g i j) =
    C (a i*b k)*(u i j*d j k*e (g i j)) by rw [map_mul]; ring,coeff_C_mul]

/--
id: F3582
from: [I0533, F3575, F3576, F3578, F3581, E03738, E03739]
keywords: [message polynomial, time projection, weighted lookup, separated factors, virtual SwiGLU]

Form every coefficient of the guarded gate message by contracting U
times E over time before multiplying the projected Down polynomial.
-/
theorem before (u e : I → J → F[X]) (b : J → F[X]) (a : I → F) (L : ℕ) :
    ∑ i, ∑ j, (1+X*(C (a i)*u i j*b j))*(X^L*e i j) =
      X^L*((∑ i, ∑ j, e i j)+X*∑ j, b j*(∑ i, C (a i)*(u i j*e i j))) := by
  rw [sum_comm, sum_comm (f:=fun i j => e i j)]
  simp only [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F3583
from: [I0533, F3582, E03738, E03739]
keywords: [coefficient plane, message degree, temporal contraction, union of levels]

At most 2L+1 coefficients of each mixed time sum are needed.
-/
theorem beforeDegree (u e : I → F[X]) (a : I → F) (L : ℕ)
    (hu : ∀ i, (u i).natDegree ≤ L) (he : ∀ i, (e i).natDegree ≤ L) :
    (∑ i, C (a i)*(u i*e i)).natDegree ≤ L+L := by
  exact natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (natDegree_C_mul_le _ _).trans (natDegree_mul_le_of_le (hu i) (he i))

/--
id: F3584
from: [I0533, F3020, F3021, F3574, E03732, E03737]
keywords: [signed envelope, linear projection, coefficient bound, trilinear product, Cauchy]

Bound the complete integer output from per-digit projection and table caps.
-/
theorem envelope (u d e : J → ℤ[X]) (U E : J → ℕ → ℤ) (L : ℕ)
    (hu : ∀ j i, i ≤ L → |(u j).coeff i| ≤ U j i)
    (he : ∀ j i, i ≤ L → |(e j).coeff i| ≤ E j i) :
    |∑ j, (u j*d j*e j).coeff L| ≤
    ∑ j, ∑ i ∈ range (L+1), ∑ k ∈ range (L-i+1),
      U j i * |(d j).coeff k| * E j (L-i-k) := by
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun j _ => ?_
  rw [LevelProduct.triangular]
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun i hi => ?_
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun k _ => ?_
  rw [abs_mul,abs_mul]
  have t := mul_le_mul_of_nonneg_right (hu j i (Nat.le_of_lt_succ (mem_range.mp hi)))
    (abs_nonneg ((d j).coeff k))
  exact mul_le_mul t (he j _ (by omega)) (abs_nonneg _)
    (le_trans (mul_nonneg (abs_nonneg _) (abs_nonneg _)) t)

/--
id: F3585
from: [I0533, F3574, E03730, E03739]
keywords: [activation rounding, error budget, finest weight grid, omitted products]

On the two finest matrix grids, every retained pair pays only the
activation error at its remaining level. Every excluded pair pays
the full activation for that pair of increments.
-/
theorem deviation (x y : ℕ → ℝ) (A : ℝ) (f η : ℕ → ℝ) (L : ℕ)
    (cap : ∀ i, i ≤ L → |f i-A| ≤ η i) :
    |(∑ i ∈ range (L+1), ∑ j ∈ range (L+1),
        x i*y j*(if i+j ≤ L then f (L-i-j) else 0)) -
      (∑ i ∈ range (L+1), x i)*(∑ j ∈ range (L+1), y j)*A| ≤
     ∑ i ∈ range (L+1), ∑ j ∈ range (L+1),
       |x i| * |y j| * (if i+j ≤ L then η (L-i-j) else |A|) := by
  rw [sum_mul,sum_mul]
  simp_rw [mul_sum,sum_mul,← sum_sub_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun i _ => ?_
  apply (abs_sum_le_sum_abs _ _).trans
  refine sum_le_sum fun j _ => ?_
  rw [← mul_sub,abs_mul,abs_mul]
  apply mul_le_mul_of_nonneg_left _ (mul_nonneg (abs_nonneg _) (abs_nonneg _))
  split
  · exact cap _ (by omega)
  · simp

end
end Akita.LevelFFN
