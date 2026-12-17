import Akita.DirectionCover
import Akita.LevelFFN
import Akita.LevelValue

/-! I0546. The normalized direction participates in a coefficient product.
The raw address can still use all its bits. -/
namespace Akita.DirectionGrid
open Finset Polynomial
noncomputable section
variable {R : Type*} [CommRing R]

/--
id: F3675
from: [I0546, F3574, F3581, E03825]
keywords: [four factors, integer grid, hidden direction, total order]

The direction digit consumes a level exactly like a matrix digit.
-/
theorem four (h u d e : R[X]) (L : ℕ) :
    (h*u*d*e).coeff L = ∑ i ∈ range (L+1), ∑ j ∈ range (L-i+1),
      ∑ k ∈ range (L-i-j+1),
        h.coeff i * u.coeff j * d.coeff k * e.coeff (L-i-j-k) := by
  rw [mul_assoc, mul_assoc h u,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc,LevelProduct.triangular,mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun k _ => by ring

def line (x y : R) := C x + X*C y
def quad (x y z : R) := C x + X*line y z

/--
id: F3676
from: [I0546, F3675, E03825, E03828]
keywords: [missing mixed term, higher table, asymmetric correction, digit increments]

Against the one-step control at the same scale, the difference only
reads the coarse input. All J-dependent terms cancel.
-/
theorem correction (a j r u v d b e f g : R) :
    (line a j*line u v*line d b*quad e f g).coeff 2 -
      (C (r*a+j)*line u v*line d b*line e f).coeff 1 =
    a*(u*d*(g-r*f)+(u*b+v*d)*(f-r*e)+v*b*e) := by
  rw [four,four]
  norm_num [line,quad,sum_range_succ,coeff_add,coeff_X_mul,coeff_C,coeff_X]
  ring

/--
id: F3677
from: [I0546, F3577, F3578, F3675, E03825]
keywords: [weighted histogram, activation levels, column projection, full product]

Keep the entire product for the challenge evaluation, including
coefficients above the requested level. Only the label side is shifted.
-/
theorem project {F : Type*} [Field F] (h u d e : F[X]) (L M : ℕ) (le : L ≤ M)
    (cap : (h*u*d).natDegree ≤ M) (he : e.natDegree ≤ L) :
    ∑ i, LevelProduct.forward M (h*u*d) i *
        LevelProduct.backward M (X^(M-L)*e) i = (h*u*d*e).coeff L := by
  have t : (X^(M-L)*e).natDegree ≤ M := by
    apply le_trans natDegree_mul_le
    rw [natDegree_X_pow]
    omega
  rw [LevelProduct.diagonal_eq _ _ cap t,
      show h*u*d*(X^(M-L)*e) = X^(M-L)*(h*u*d*e) by ring]
  have q : (X^(M-L)*(h*u*d*e)).coeff (M-L+L) = (h*u*d*e).coeff L := by
    rw [add_comm (M-L),coeff_X_pow_mul]
  rwa [Nat.sub_add_cancel le] at q

/--
id: F3678
from: [I0546, F3662, E03825, E03828]
keywords: [coarse digit energy, centered refinement, input width, norm envelope]

A signed digit at half the radix gives a dimension-dependent energy
bound. The squared bound below is the square of L+16r.
-/
theorem energy (a j : Fin 1024 → ℤ) (r L : ℤ) (hr : 0 < r) (hl : 0 < L)
    (hj : ∀ i, -r ≤ 2*j i ∧ 2*j i < r)
    (hh : ∑ i, (r*a i+j i)^2 ≤ L^2) :
    r^2 * ∑ i, (a i)^2 ≤ (L+16*r)^2 := by
  have ub : ∑ i, (2*j i)^2 ≤ 1024*r^2 := by
    apply le_trans (b := ∑ _ : Fin 1024, r^2)
    · exact sum_le_sum fun i _ => by
        have h := hj i
        nlinarith [mul_nonneg (show 0 ≤ r-2*j i by omega) (show 0 ≤ r+2*j i by omega)]
    simp
  have pos : 0 < 64*r*L := by positivity
  apply le_of_mul_le_mul_left _ pos
  have w : 64*r*L*(r^2*∑ i, (a i)^2) ≤
      (L+16*r)*(64*r*∑ i, (r*a i+j i)^2) + (L+16*r)*(L*∑ i, (2*j i)^2) := by
    simp only [mul_sum,←sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    nlinarith only [sq_nonneg (32*r*(r*a i+j i)+L*(2*j i))]
  have s := mul_le_mul_of_nonneg_left hh (show 0 ≤ (L+16*r)*(64*r) by positivity)
  have v := mul_le_mul_of_nonneg_left ub (show 0 ≤ (L+16*r)*L by positivity)
  linarith only [w,s,v]

/--
id: F3679
from: [I0546, F3676, E03825]
keywords: [direct rounding, table difference, signed carry, refinement]

For two directly rounded values of the same real input the
higher-level correction fits the signed half-radix interval with
both endpoints allowed when the radix is even.
-/
theorem roundDiff (x : ℝ) (a b s : ℤ) (hs : 0 < s)
    (ha : -1 ≤ 2*(x-a) ∧ 2*(x-a)<1)
    (hb : -1 ≤ 2*(2*(s:ℝ)*x-b) ∧ 2*(2*(s:ℝ)*x-b)<1) :
    |b-2*s*a| ≤ s := by
  have u : 0 < (s:ℝ) := by exact_mod_cast hs
  have e : (-(2*s+1):ℝ) < 2*((b:ℝ)-2*s*a) ∧ 2*((b:ℝ)-2*s*a)<(2*s+1:ℝ) := by
    constructor <;> linarith only [hb.1,hb.2,mul_le_mul_of_nonneg_left ha.1 u.le,
      mul_lt_mul_of_pos_left ha.2 u]
  have z : -(2*s+1)<2*(b-2*s*a) ∧ 2*(b-2*s*a)<2*s+1 := by exact_mod_cast e
  rw [abs_le]
  omega

end
end Akita.DirectionGrid
