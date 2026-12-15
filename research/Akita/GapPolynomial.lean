import Akita.AffineLookup

/-! I0345. Certify many different upper bounds by testing the
support of one ordinary polynomial. No negative powers occur. -/
namespace Akita.GapPolynomial
open Finset Polynomial
open Suffix (Q bound)
noncomputable section
variable {F I : Type*} [Field F] {p : ℕ}

def raw (F : Type*) [Field F] (s : Finset I) (L : ℕ) (m x : I → ℕ) : F[X] :=
  ∑ i ∈ s, X^(m i+(L-x i))

def report (L K : ℕ) (h : ℕ → F) : F[X] :=
  ∑ j ∈ range (K+1), monomial (L+j) (h j)

def counts (F : Type*) [Field F] (s : Finset I) (m x : I → ℕ) (j : ℕ) : F :=
  ((s.filter fun i => m i-x i=j).card : F)

def left (s : Finset I) (L : ℕ) (m x : I → ℕ) (r : F) :=
  ∑ i ∈ s, r^(m i)*r^(L-x i)

def right (L K : ℕ) (h : ℕ → F) (r : F) :=
  r^L*(∑ j ∈ range (K+1), h j*r^j)

/--
id: F2411
from: [I0345, F0949, E02605]
keywords: [generating function, complement, histogram, variable upper bound]

A valid comparison has an honest histogram shared by all
occurrences, with arbitrary repetitions and upper endpoints.
-/
theorem honest (F : Type*) [Field F] (s : Finset I) (L K : ℕ) (m x : I → ℕ)
    (width : ∀ i ∈ s, m i ≤ K) (ok : ∀ i ∈ s, x i ≤ L ∧ x i ≤ m i) :
    raw F s L m x = report L K (counts F s m x) := by
  have span : ∀ i ∈ s, m i-x i ∈ range (K+1) := by
    intro i hi
    exact mem_range.mpr (by have := width i hi; omega)
  unfold raw report
  rw [← sum_fiberwise_of_maps_to (g:=fun i => m i-x i) span]
  refine sum_congr rfl fun j _ => ?_
  have e (i : I) (hi : i ∈ s.filter fun i => m i-x i=j) :
      (X:F[X])^(m i+(L-x i)) = X^(L+j) := by
    obtain ⟨h,k⟩ := mem_filter.mp hi
    have := ok i h
    rw [show m i+(L-x i)=L+j by omega]
  rw [sum_congr rfl e,sum_const,nsmul_eq_mul,← C_mul_X_pow_eq_monomial]
  simp [counts]

/--
id: F2412
from: [I0345, F1802, E02605]
keywords: [geometric weights, transpose, public column, polynomial evaluation]

The two evaluations require only a separable weight and one
linear reading of the histogram. The point zero is admissible.
-/
theorem evals (s : Finset I) (L K : ℕ) (m x : I → ℕ) (h : ℕ → F) (r : F) :
    (raw F s L m x).eval r=left s L m x r ∧ (report L K h).eval r=right L K h r := by
  simp only [raw,report,eval_finset_sum,eval_mul,eval_X_pow,eval_monomial,pow_add,left,right,mul_sum]
  exact ⟨True.intro,sum_congr rfl fun i _ => by ring⟩

/--
id: F2413
from: [I0345, F1802, E02605]
keywords: [positive count, forbidden coefficients, upper violation, characteristic]

Below the shift each coefficient is exactly a count of violations
of a specified magnitude. No choice of reported field values changes it.
-/
theorem low (s : Finset I) (L K : ℕ) (m x : I → ℕ) (h : ℕ → F)
    (j : ℕ) (hj : j<L) :
    (raw F s L m x-report L K h).coeff j =
      ((s.filter fun i => j=m i+(L-x i)).card : F) := by
  have vanish : (report L K h).coeff j=0 := by
    rw [report,finset_sum_coeff]
    exact sum_eq_zero fun _ _ => coeff_monomial_of_ne _ (by omega)
  rw [coeff_sub,vanish,sub_zero,raw,finset_sum_coeff]
  simp only [coeff_X_pow]
  exact sum_boole _ _

/--
id: F2414
from: [I0345, F2413, E02605]
keywords: [conditional range, histogram soundness, nonzero polynomial, arbitrary coefficients]

Any upper violation leaves a nonzero polynomial when the
population is below the characteristic.
-/
theorem wrong [CharP F p] (s : Finset I) (L K : ℕ) (m x : I → ℕ) (h : ℕ → F)
    (small : s.card<p) (bad : ∃ i ∈ s, m i<x i ∧ x i≤L) :
    raw F s L m x - report L K h ≠ 0 := by
  obtain ⟨i,hi,hx⟩ := bad
  let j := m i+(L-x i)
  have hj : j<L := by unfold j; omega
  let a := s.filter fun i => j=m i+(L-x i)
  have k : 0<a.card := card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩
  have v : a.card<p := lt_of_le_of_lt (card_filter_le ..) small
  intro eq
  have r := low s L K m x h j hj
  rw [eq,coeff_zero] at r
  exact Nat.not_dvd_of_pos_of_lt k v ((CharP.cast_eq_zero_iff F p a.card).mp r.symm)

/--
id: F2415
from: [I0345, F1805, E02605]
keywords: [support degree, upper bound, lookup, polynomial]

The degree depends on the two public endpoint caps rather
than the number of simultaneous comparisons.
-/
theorem degree (s : Finset I) (L K : ℕ) (m x : I → ℕ) (h : ℕ → F)
    (width : ∀ i ∈ s, m i ≤ K) :
    (raw F s L m x - report L K h).natDegree ≤ L+K := by
  refine (natDegree_sub_le ..).trans (max_le ?_ ?_)
  · unfold raw
    exact natDegree_sum_le_of_forall_le _ _ fun i hi => by
      rw [natDegree_X_pow]
      have := width i hi
      omega
  · unfold report
    exact natDegree_sum_le_of_forall_le _ _ fun i hi =>
      (natDegree_monomial_le _).trans (by have := mem_range.mp hi; omega)

variable [Fintype F] [DecidableEq F] [CharP F p]

/--
id: F2416
from: [I0345, F1468, F2412, F2414, F2415, E02605]
keywords: [independent evaluations, two powers, fixed prefix, variable upper bounds]

Both evaluations use the same precommitted field histogram.
An erroneous comparison must pass twice on the same discrepancy.
-/
theorem risk (s : Finset I) (L K : ℕ) (m x : I → ℕ) (h : ℕ → F)
    (small : s.card<p) (width : ∀ i ∈ s, m i ≤ K)
    (bad : ∃ i ∈ s, m i<x i ∧ x i≤L) (a : Finset (F × F))
    (ok : ∀ r ∈ a, left s L m x r.1 = right L K h r.1 ∧
      left s L m x r.2 = right L K h r.2) :
    bound (Q F*Q F) ((L+K)*(L+K)) a := by
  let f := raw F s L m x - report L K h
  have ne : f≠0 := wrong s L K m x h small bad
  have cap : bound (Q F) (L+K) f.roots.toFinset := by
    have le := (Multiset.toFinset_card_le f.roots).trans
      ((card_roots' f).trans (degree s L K m x h width))
    exact Nat.mul_le_mul_right _ le
  have root (r : F) (e : left s L m x r = right L K h r) : r∈f.roots.toFinset := by
    rw [Multiset.mem_toFinset,mem_roots ne]
    change f.eval r=0
    obtain ⟨l,g⟩ := evals s L K m x h r
    rw [show f=raw F s L m x-report L K h from rfl,eval_sub,l,g,e,sub_self]
  exact TwoPoints.twice _ cap a fun r hr => ⟨root _ (ok r hr).1,root _ (ok r hr).2⟩

end
end Akita.GapPolynomial
