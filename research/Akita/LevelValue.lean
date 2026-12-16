import Akita.LevelProduct

/-! I0534. Signed diagonal completion on a common fine attention key. -/
namespace Akita.LevelValue
open Finset Polynomial LevelProduct
noncomputable section
variable {I J F : Type*} [Field F] {L : ℕ}

/--
id: F3586
from: [I0534, E03735, E03744]
keywords: [attention, fine mass, diagonal anchor, signed variation, nearest rounding]

After diagonal completion the scaled row discrepancy is bounded by
one coarse unit per other visible key. The set excludes the anchor.
-/
theorem discrepancy (s : Finset I) (e f : I → ℤ) (R r : ℤ)
    (close : ∀ i ∈ s, 2*|r*e i-f i| ≤ r) :
    (∑ i ∈ s, |r*e i-f i|) + |r*(R-∑ i ∈ s, e i)-(r*R-∑ i ∈ s, f i)| ≤
      s.card*r := by
  have h := sum_le_sum close
  rw [← mul_sum,sum_const,nsmul_eq_mul] at h
  rw [show r*(R-∑ i ∈ s, e i)-(r*R-∑ i ∈ s, f i) =
    -(∑ i ∈ s, (r*e i-f i)) by rw [sum_sub_distrib,← mul_sum]; ring,abs_neg]
  have k := abs_sum_le_sum_abs (fun i => r*e i-f i) s
  omega

/--
id: F3587
from: [I0534, F3586, E03743, E03744]
keywords: [attention, signed mass, row bound, common threshold]

The off-diagonal levels are nonnegative. Only the fine completion is
required to be nonnegative.
-/
theorem mass (s : Finset I) (e f : I → ℤ) (R r : ℤ) (hr : 0 < r)
    (pos : ∀ i ∈ s, 0 ≤ e i) (fine : ∑ i ∈ s, f i ≤ r*R)
    (close : ∀ i ∈ s, 2*|r*e i-f i| ≤ r) :
    (∑ i ∈ s, |e i|) + |R-∑ i ∈ s, e i| ≤ R+s.card := by
  have a := discrepancy s e f R r close
  have b := sum_le_sum (s:=s) (fun i _ => le_abs_self (r*e i-f i))
  rw [sum_sub_distrib,← mul_sum] at b
  have c := neg_le_abs (r*(R-∑ i ∈ s, e i)-(r*R-∑ i ∈ s, f i))
  rw [sum_congr rfl fun i hi => abs_of_nonneg (pos i hi)]
  apply le_of_mul_le_mul_left _ hr
  rw [mul_add,← abs_of_pos hr,← abs_mul,abs_of_pos hr,mul_sub,mul_add]
  rw [add_comm,← le_sub_iff_add_le,abs_le]
  constructor
  · linarith only [a,b,c,fine]
  · linarith only [mul_nonneg hr.le (show (0:ℤ) ≤ s.card by simp)]

/--
id: F3588
from: [I0534, F3587, E03744]
keywords: [projected value, signed envelope, diagonal remainder, integer lift]

Apply any verified row mass bound to the projected values at one digit.
-/
theorem weighted (s : Finset I) (e v : I → ℤ) (R a M A : ℤ)
    (cap : (∑ i ∈ s, |e i|) + |R-∑ i ∈ s, e i| ≤ M)
    (box : ∀ i ∈ s, |v i| ≤ A) (anchor : |a| ≤ A) :
    |(∑ i ∈ s, e i*v i)+(R-∑ i ∈ s, e i)*a| ≤ M*A := by
  apply (abs_add_le _ _).trans
  apply le_trans _ (mul_le_mul_of_nonneg_right cap ((abs_nonneg a).trans anchor))
  rw [add_mul,sum_mul,abs_mul]
  refine add_le_add ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_))
    (mul_le_mul_of_nonneg_left anchor (abs_nonneg _))
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (box i hi) (abs_nonneg _)

/--
id: F3589
from: [I0534, I0436, F2969, F3287, E03744]
keywords: [causal attention, diagonal completion, projected output, coefficient extraction]

One constant polynomial and one centered value per visible occurrence
give every coefficient of the completed attention row.
-/
theorem center [Fintype J] (s : Finset I) (v : I → J → F[X]) (a o : J → F[X])
    (e : I → F[X]) (R : F[X]) :
    ∑ j, ((∑ i ∈ s, e i*v i j)+(R-∑ i ∈ s, e i)*a j)*o j =
      R*(∑ j, a j*o j)+∑ i ∈ s, (∑ j, (v i j-a j)*o j)*e i := by
  conv_rhs =>
    rw [mul_sum]
    arg 2
    simp only [sum_mul]
    rw [sum_comm]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have h : (∑ i ∈ s, (v i j-a j)*o j*e i) =
      ((∑ i ∈ s, e i*v i j)-(∑ i ∈ s, e i)*a j)*o j := by
    rw [sum_mul,← sum_sub_distrib,sum_mul]
    exact sum_congr rfl fun i _ => by ring
  rw [h]
  ring

/--
id: F3590
from: [I0534, F3589, E03744]
keywords: [value lanes, digit polynomial, degree bound, projected direction]

Centering and collecting the lanes does not increase the product degree.
-/
theorem degree [Fintype J] (v a o : J → F[X])
    (hv : ∀ j, (v j).natDegree ≤ L) (ha : ∀ j, (a j).natDegree ≤ L)
    (ho : ∀ j, (o j).natDegree ≤ L) :
    (∑ j, (v j-a j)*o j).natDegree ≤ L+L := by
  exact natDegree_sum_le_of_forall_le _ _ fun j _ =>
    natDegree_mul_le_of_le ((natDegree_sub_le _ _).trans (max_le (hv j) (ha j))) (ho j)

/--
id: F3591
from: [I0534, F3577, F3579, F3580, F3590, E03744]
keywords: [fine threshold, predecessor, causal attention, projected polynomial, weighted lookup]

The aggregated direction w, its slack coefficient and the predecessor
coefficient use the same guarded column test.
-/
theorem joined (w e : F[X]) (u v f : F) (hw : w.natDegree ≤ L+L)
    (he : e.natDegree ≤ L) :
    ∑ j, forward (L+L+1) (w+C u+X^(L+L+1)*C v) j *
      backward (L+L+1) (attentionRight L e f) j =
      (w*e).coeff L + u*e.coeff L + v*f := by
  have top : (w+C u).natDegree ≤ L+L :=
    natDegree_add_le_of_degree_le hw (by simp)
  have low : ((X:F[X])^(L+1)*e).natDegree ≤ L+L+1 := by
    rw [show L+L+1=L+1+L by omega]
    exact natDegree_mul_le_of_le (show ((X:F[X])^(L+1)).natDegree ≤ L+1 by simp) he
  have al : (w+C u+X^(L+L+1)*C v).natDegree ≤ L+L+1 :=
    natDegree_add_le_of_degree_le (Nat.le_succ_of_le top) (by rw [mul_comm]; exact natDegree_C_mul_X_pow_le _ _)
  have ar : (attentionRight L e f).natDegree ≤ L+L+1 :=
    natDegree_add_le_of_degree_le low (by simp)
  rw [diagonal_eq _ _ al ar]
  have t : ((w+C u)*C f).coeff (L+L+1) = 0 := by
    rw [coeff_mul_C,coeff_eq_zero_of_natDegree_lt (Nat.lt_succ_of_le top),zero_mul]
  have p : ((w+C u)*(X^(L+1)*e)).coeff (L+L+1) = (w*e).coeff L + u*e.coeff L := by
    rw [show (w+C u)*(X^(L+1)*e) = X^(L+1)*((w+C u)*e) by ring,
      Nat.add_assoc,coeff_X_pow_mul,add_mul,coeff_add,coeff_C_mul]
  unfold attentionRight
  rw [add_mul,mul_add,coeff_add,coeff_add,t,p,add_zero,mul_assoc (X^(L+L+1)),
    coeff_X_pow_mul',if_pos le_rfl,Nat.sub_self,coeff_C_mul,coeff_add,
    coeff_X_pow_mul',if_neg (by omega),zero_add,coeff_C_zero]

end
end Akita.LevelValue
