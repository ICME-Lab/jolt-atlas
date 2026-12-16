import Akita.ColumnLookup
import Mathlib.Algebra.BigOperators.Intervals

/-! I0532. Keep a chosen coefficient of a trilinear product. The factors
can be digit projections of two registered matrices and a cumulative
column of a fixed nonlinear table. -/
namespace Akita.LevelProduct
open Finset Polynomial ColumnLookup
noncomputable section
variable {I F R : Type*} [CommRing R] [Field F] {L m : ℕ}

/--
id: F3574
from: [I0532, E03728, E03729, E03730]
keywords: [total level, polynomial coefficient, three factors, cumulative grid]

The two digit indices consume part of the level and the third factor
returns its whole approximation at the remaining level.
-/
theorem triangular (a b e : R[X]) (L : ℕ) :
    (a*b*e).coeff L =
      ∑ j ∈ range (L+1), ∑ k ∈ range (L-j+1),
        a.coeff j * b.coeff k * e.coeff (L-j-k) := by
  rw [mul_assoc,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
  refine sum_congr rfl fun j _ => ?_
  rw [coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,mul_sum]
  exact sum_congr rfl fun k _ => (mul_assoc _ _ _).symm

def forward (m : ℕ) (a : F[X]) : Fin (m+1) → F := fun j => a.coeff j.val
def backward (m : ℕ) (e : F[X]) : Fin (m+1) → F := fun j => e.coeff (m-j.val)

/--
id: F3575
from: [I0532, I0272, E03733]
keywords: [column lookup, coefficient vector, guard, forward direction]

The occurrence mixes all projected coefficients with a unit guard.
-/
theorem forward_eq (a : F[X]) (ha : a.natDegree ≤ m) :
    left (forward m a) = 1 + X*a := by
  have h : (∑ j : Fin (m+1), monomial j.val (a.coeff j.val)) = a := by
    rw [Fin.sum_univ_eq_sum_range (fun j => monomial j (a.coeff j))]
    exact (a.as_sum_range' _ (Nat.lt_succ_of_le ha)).symm
  unfold left forward
  congr 1
  conv_rhs => rw [← h,mul_sum]
  exact sum_congr rfl fun i _ => by
    rw [← C_mul_X_pow_eq_monomial,← C_mul_X_pow_eq_monomial,pow_succ]
    ring

/--
id: F3576
from: [I0532, I0272, E03733]
keywords: [column lookup, coefficient vector, reversed direction, table evaluation]

The table mixes its coefficients in the reverse order.
-/
theorem backward_eq (e : F[X]) (he : e.natDegree ≤ m) :
    right (backward m e) = e := by
  simp only [right,backward,Nat.add_sub_cancel]
  let g (j : ℕ) := monomial j (e.coeff j)
  calc
    _ = ∑ j ∈ range (m+1), g (m+1-1-j) := by
      simpa [g] using Fin.sum_univ_eq_sum_range (fun j => g (m+1-1-j)) (m+1)
    _ = _ := (sum_range_reflect g (m+1)).trans (e.as_sum_range' _ (Nat.lt_succ_of_le he)).symm

/--
id: F3577
from: [I0532, F1802, F3575, F3576, E03733]
keywords: [coefficient extraction, diagonal, weighted lookup, guard]

The column diagonal is the requested product coefficient.
-/
theorem diagonal_eq (a e : F[X]) (ha : a.natDegree ≤ m) (he : e.natDegree ≤ m) :
    ∑ j, forward m a j * backward m e j = (a*e).coeff m := by
  rw [← ColumnLookup.diagonal,forward_eq a ha,backward_eq e he,add_mul,one_mul,
    coeff_add,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le he),zero_add,
    mul_assoc,coeff_X_mul]

/--
id: F3578
from: [I0532, F3574, F3577, E03730, E03733]
keywords: [SwiGLU, coefficient extraction, total level, weighted column, virtual FFN]

The projected product of Up and Down can use a shifted activation column.
-/
theorem gate (a b e : F[X]) (ha : a.natDegree ≤ L) (hb : b.natDegree ≤ L)
    (he : e.natDegree ≤ L) :
    ∑ j, forward (L+L) (a*b) j * backward (L+L) (X^L*e) j =
      (a*b*e).coeff L := by
  have h : (X^L*e).natDegree ≤ L+L :=
    natDegree_mul_le_of_le (show ((X:F[X])^L).natDegree ≤ L by simp) he
  rw [diagonal_eq _ _ (natDegree_mul_le_of_le ha hb) h,
    show a*b*(X^L*e) = X^L*(a*b*e) by ring,coeff_X_pow_mul]

def attentionLeft (L : ℕ) (a b : F[X]) (u v : F) :=
  a*b + C u + X^(L+L+1)*C v
def attentionRight (L : ℕ) (e : F[X]) (f : F) :=
  X^(L+1)*e + C f

/--
id: F3579
from: [I0532, I0436, F3574, F3577, E03733]
keywords: [attention, mass slack, predecessor, coefficient extraction, diagonal correction]

One longer pair of vectors also carries the fine-level sum and the
predecessor check at the same key.
-/
theorem attention (a b e : F[X]) (u v f : F) (ha : a.natDegree ≤ L)
    (hb : b.natDegree ≤ L) (he : e.natDegree ≤ L) :
    ∑ j, forward (L+L+1) (attentionLeft L a b u v) j *
      backward (L+L+1) (attentionRight L e f) j =
      (a*b*e).coeff L + u*e.coeff L + v*f := by
  have top : (a*b+C u).natDegree ≤ L+L :=
    natDegree_add_le_of_degree_le (natDegree_mul_le_of_le ha hb) (by simp)
  have low : ((X:F[X])^(L+1)*e).natDegree ≤ L+L+1 := by
    rw [show L+L+1=L+1+L by omega]
    exact natDegree_mul_le_of_le (show ((X:F[X])^(L+1)).natDegree ≤ L+1 by simp) he
  have al : (attentionLeft L a b u v).natDegree ≤ L+L+1 :=
    natDegree_add_le_of_degree_le (Nat.le_succ_of_le top) (by rw [mul_comm]; exact natDegree_C_mul_X_pow_le _ _)
  have ar : (attentionRight L e f).natDegree ≤ L+L+1 :=
    natDegree_add_le_of_degree_le low (by simp)
  rw [diagonal_eq _ _ al ar]
  have t : ((a*b+C u)*C f).coeff (L+L+1) = 0 := by
    rw [coeff_mul_C,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le top),zero_mul]
  have p : ((a*b+C u)*(X^(L+1)*e)).coeff (L+L+1) = (a*b*e).coeff L + u*e.coeff L := by
    rw [show (a*b+C u)*(X^(L+1)*e) = X^(L+1)*((a*b+C u)*e) by ring,
      Nat.add_assoc,coeff_X_pow_mul,add_mul,coeff_add,coeff_C_mul]
  unfold attentionLeft attentionRight
  rw [add_mul,mul_add,coeff_add,coeff_add,t,p,add_zero,mul_assoc (X^(L+L+1)),
    coeff_X_pow_mul',if_pos le_rfl,Nat.sub_self,coeff_C_mul,coeff_add,
    coeff_X_pow_mul',if_neg (by omega),zero_add,coeff_C_zero]

/--
id: F3580
from: [I0532, F1812, F3575, F3576, F3577, E03733]
keywords: [two poles, adaptive histogram, coefficient extraction, soundness, ideal experiment]

One univariate draw followed by the adaptive histogram and two pole
tests gives the original column bound at the selected degree.
-/
theorem risk [Fintype F] [DecidableEq F] {p : ℕ} [CharP F p] (s : Finset I) (u : I → F)
    (w : I → F[X]) (e : F → F[X]) (hw : ∀ i, (w i).natDegree ≤ m)
    (he : ∀ x, (e x).natDegree ≤ m) (D : Finset F) (small : s.card < p)
    (b : F[X]) (size : b.natDegree ≤ 2*(m+1)-1)
    (bad : (∃ i ∈ s, u i ∉ D) ∨ b.coeff (m+1) ≠ ∑ i ∈ s, (w i*e (u i)).coeff m)
    (c : F → F → F) (a : Finset (F × F × F))
    (table : ∀ y ∈ a, b.eval y.1 = ∑ x ∈ D, c y.1 x * (e x).eval y.1)
    (ok : ∀ y ∈ a, passes s u (fun i => 1+y.1*(w i).eval y.1) D (c y.1) y.2.1 ∧
      passes s u (fun i => 1+y.1*(w i).eval y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (max (m+1) (2*(m+1)-1) * Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  apply ColumnLookup.risk s u (fun i => forward m (w i)) (fun x => backward m (e x))
    D small b size _ c a
  · simpa only [readAt,backward_eq _ (he _)] using table
  · have mix (z : F) : weights (fun i => forward m (w i)) z = fun i => 1+z*(w i).eval z := by
      funext i
      simp only [weights,forward_eq _ (hw i),eval_add,eval_one,eval_mul,eval_X]
    simpa only [mix] using ok
  · simpa only [diagonal_eq _ _ (hw _) (he _)] using bad

end
end Akita.LevelProduct
