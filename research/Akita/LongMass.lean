import Akita.CenteredMass

/-! A threshold, an ordered prefix of predecessor increments and one pivot. -/
namespace Akita.LongMass
open Finset
variable {J : Type*} [Fintype J]

/--
id: F5520
from: [I0737, F2966, F4132]
keywords: [normalization, integer slack, common mass, arbitrary scale]

A local table price gives a bound independent of how the scores are
distributed. The term after the cardinality is an integer quotient.
-/
theorem slacks (e f : J → ℤ) (M c : ℤ) (hc : 0 < c)
    (edge : ∀ i, c * (f i - e i - 1) ≤ e i)
    (pass : ∑ i, e i ≤ M) (fail : M < ∑ i, f i) :
    0 ≤ M - ∑ i, e i ∧ 0 ≤ ∑ i, f i - M - 1 ∧
    (M - ∑ i, e i) + (∑ i, f i - M - 1) ≤ (Fintype.card J:ℤ) + M / c - 1 := by
  have h := sum_le_sum (s:=univ) fun i _ => edge i
  rw [← mul_sum, sum_sub_distrib, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one] at h
  have h' := (Int.le_ediv_iff_mul_le hc).mpr (show
      ((∑ i, f i) - (∑ i, e i) - Fintype.card J) * c ≤ M by
    rw [mul_comm]
    exact h.trans pass)
  omega

/--
id: F5521
from: [I0737, F4135]
keywords: [equal scores, integer attention, mass deficit, uniform row]

If a passing row has more keys than units, one identical nonnegative
integer weight per key must vanish. Diagonal fill returns only the anchor.
-/
theorem collapse (x M d : ℤ) (v : J → ℤ) (hx : 0 ≤ x)
    (wide : M < (Fintype.card J:ℤ)) (pass : ∑ _i : J, x ≤ M) :
    x = 0 ∧ (∑ i, x * v i) + (M - ∑ _i : J, x) * d = M * d := by
  rw [sum_const, card_univ, nsmul_eq_mul] at pass
  have zero : x = 0 := by
    by_contra ne
    have h := mul_le_mul_of_nonneg_left (show 1 ≤ x by omega)
      (show (0:ℤ) ≤ Fintype.card J by positivity)
    omega
  simp [zero]

/--
id: F5522
from: [I0737, E05274]
keywords: [equal scores, unit jump, step price, predecessor]

For a flat crossing, a strict product inequality forces the jump to be
one. It applies to the price 1916 at mass 32768 from 18 keys onwards.
-/
theorem jump (n M c e f : ℤ) (hn : 0 < n) (large : M < n*c)
    (edge : c*(f-e-1) ≤ e) (hc : 0 < c)
    (pass : n*e ≤ M) (fail : M < n*f) : f = e + 1 := by
  have a : e < f := lt_of_mul_lt_mul_left (pass.trans_lt fail) hn.le
  have b : e < c := lt_of_mul_lt_mul_left (pass.trans_lt large) hn.le
  by_contra ne
  have := mul_le_mul_of_nonneg_left (show 1 ≤ f-e-1 by omega) hc.le
  omega

def filled (Z : ℤ) (d : ℕ → ℤ) (p : ℕ) := Z + ∑ i ∈ range p, d i

private theorem step (Z : ℤ) (d : ℕ → ℤ) (p : ℕ) :
    filled Z d (p+1) = filled Z d p + d p := by
  simp [filled, sum_range_succ, add_assoc]

private theorem ordered (Z : ℤ) {d : ℕ → ℤ} (h : ∀ i, 0 ≤ d i) :
    Monotone (filled Z d) := by
  apply monotone_nat_of_le_succ
  intro i
  rw [step]
  exact le_add_of_nonneg_right (h i)

/--
id: F5523
from: [I0737, F2957]
keywords: [integer attention, ordered prefix, pivot, monotone crossing]

A global crossing is equivalent to a unique passing prefix whose very
next increment fails. Zero steps do not introduce ties.
-/
theorem pivot (Z M : ℤ) (d : ℕ → ℤ) (n : ℕ) (h : ∀ i, 0 ≤ d i) :
    (Z ≤ M ∧ M < filled Z d n) ↔
      ∃! p, p < n ∧ filled Z d p ≤ M ∧ M < filled Z d p + d p := by
  have hz : filled Z d 0 = Z := by simp [filled]
  have mono := ordered Z h
  constructor
  · rintro ⟨lo,hi⟩
    have hit : ∃ p, p < n ∧ filled Z d p ≤ M ∧ M < filled Z d p + d p := by
      induction n with
      | zero => omega
      | succ n ih =>
        by_cases le : filled Z d n ≤ M
        · exact ⟨n,by omega,le,by rwa [step] at hi⟩
        · obtain ⟨p,hp⟩ := ih (by omega)
          exact ⟨p,by omega,hp.2⟩
    obtain ⟨p,hp⟩ := hit
    refine ⟨p,hp,?_⟩
    rintro q ⟨_,lq,hq⟩
    rcases lt_trichotomy q p with lt|eq|gt
    · have := mono (show q+1 ≤ p by omega)
      rw [step] at this
      omega
    · exact eq
    · have := mono (show p+1 ≤ q by omega)
      rw [step] at this
      omega
  · rintro ⟨p,⟨lt,lo,hi⟩,_⟩
    have a := mono (Nat.zero_le p)
    have b := mono (show p+1 ≤ n by omega)
    rw [step] at b
    omega

/--
id: F5524
from: [I0737, F5523]
keywords: [pivot residual, integer attention, exact budget, adjacent step]

Both slacks at the pivot together cost strictly less than one increment.
-/
theorem residual (S M d B : ℤ) (lo : S ≤ M) (hi : M < S + d) (cap : d ≤ B) :
    0 ≤ M - S ∧ 0 ≤ S + d - M - 1 ∧
    (M - S) + (S + d - M - 1) < B ∧ S + (M - S) = M := by
  omega

/--
id: F5525
from: [I0737, F5522, F5524]
keywords: [flat row, ordered prefix, integer softmax, uniform rounding]

In the unit-step case the residual vanishes. All integers assigned are
a floor or ceiling of the ideal equal allocation.
-/
theorem balanced (n p : ℕ) (M e : ℤ) (hp : p < n)
    (lo : (n:ℤ)*e + p ≤ M) (hi : M < (n:ℤ)*e + p + 1) (i : ℕ) :
    let w := if i < p then e+1 else e
    M = (n:ℤ)*e + p ∧ |(n:ℤ)*w - M| < n := by
  dsimp
  split
  · rw [abs_lt, mul_add, mul_one]
    omega
  · rw [abs_lt]
    omega

/--
id: F5526
from: [I0737, F4136, F3882]
keywords: [pivot value, lookup, typed coefficient, centered attention, paired label]

With current labels e at adjusted gaps and predecessor labels f, the
existing coefficient carries the chosen output, row total and pivot jump.
-/
theorem project {F : Type*} [Field F] [DecidableEq J] (e f v : J → F)
    (p : J) (M t u q : F) :
    let z := fun i => if i = p then q else 0
    t*M*v p + ∑ i, (JointColumn.gap (t*(v i - v p) + u - z i) (z i) *
      JointColumn.line (f i) (e i)).coeff 2 =
    t*((∑ i, e i*v i)+(M - ∑ i, e i)*v p) + u*∑ i, e i + q*(f p - e p) := by
  intro z
  have term (i : J) :
      (JointColumn.gap (t*(v i - v p) + u - z i) (z i) *
          JointColumn.line (f i) (e i)).coeff 2 =
      t*(e i*v i) - (t*v p)*e i + u*e i + (if i = p then q*(f p-e p) else 0) := by
    rw [(JointColumn.address _ _ _ _ (0:F)).1]
    by_cases h : i = p <;> simp [z,h] <;> ring
  simp_rw [term]
  rw [sum_add_distrib, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, ← mul_sum]
  simp
  ring

end Akita.LongMass
