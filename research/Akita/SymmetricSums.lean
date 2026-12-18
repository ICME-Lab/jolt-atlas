import Akita.SymmetricPrice

/-! I0694. A one-sided upper bound on each diagonal and a
digit charge suffice in every reduction order. -/
namespace Akita.SymmetricSums
open Finset CoarseMoment SymmetricPrice
variable {I : Type} [Fintype I]

def debit (u : I → ℤ) (K : ℤ) := ∑ i, price K (u i)

def entry (s : Finset I) (h u k w : I → ℤ) (K : ℤ) :=
  ∑ i ∈ s, pair K (h i) (u i) (k i) (w i)

/--
id: F4866
from: [I0691, I0694, F4831, F4862, E04894, E04895]
keywords: [diagonal charge, mixed projection, digit distribution, moment identity]

The full cost separates into a checked diagonal and a statistic
of the high digit alone.
-/
theorem total (h u : I → ℤ) (A K : ℤ) :
    (∑ i, cost K (price K) (h i) (u i)) = 2*(K*A+moment h u K A)+debit u K := by
  have t : (∑ i, 2*h i*v K (h i) (u i)) =
      2*(K*RatioDirection.norm h+∑ i, u i*h i) := by
    simp only [RatioDirection.norm,mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by unfold v; ring
  simp only [cost,sum_add_distrib,t,debit,moment]
  ring

/--
id: F4867
from: [I0376, I0518, I0529, I0694, F2583, F3559, F4862, F4865, F4866, E04893, E04895]
keywords: [symmetric partial sum, arbitrary subset, diagonal moments, integer accumulator]

The full digit charges certify all signed partial sums of the
packed cross entry. Neither direction needs a coordinate cap.
-/
theorem subsets (s : Finset I) (h u k w : I → ℤ) (A K : ℤ) (hk : 0 < K) :
    2*|entry s h u k w K| ≤ 2*(K*A+moment h u K A)+debit u K+
      (2*(K*A+moment k w K A)+debit w K) := by
  rw [← total,← total]
  unfold entry
  apply (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by decide : (0:ℤ)≤2)).trans
  rw [mul_sum,← sum_add_distrib]
  apply (sum_le_sum (s:=s) fun i _ => cross K (h i) (u i) (k i) (w i) hk).trans
  exact sum_le_sum_of_subset_of_nonneg (subset_univ s)
    fun i _ _ => add_nonneg (nonneg _ _ _ hk) (nonneg _ _ _ hk)

/--
id: F4868
from: [I0694, F4864, E04894, E04895]
keywords: [alphabet cap, aggregate correction, high word, signed hinge]

A uniform replacement for the high histogram is tight on endpoint
digits of either sign.
-/
theorem cap (u : I → ℤ) (K U : ℤ) (hk : 0 < K) (uk : U ≤ K)
    (hu : ∀ i, |u i| ≤ U) : debit u K ≤ Fintype.card I*max 0 (2*U-K) := by
  have step (i : I) : price K (u i) ≤ max 0 (2*U-K) := by
    rw [hinge _ _ hk ((hu i).trans uk)]
    exact max_le_max le_rfl (by linarith only [hu i])
  simpa [debit] using (sum_le_sum (s:=univ) (fun i _ => step i))

/--
id: F4869
from: [I0691, I0694, F4867, F4868, E04894, E04897]
keywords: [symmetric cross bound, short moment, high alphabet, arbitrary reduction order]

A common public bound protects each symmetric partial entry
using just the signed upper limits on both short moments.
-/
theorem bound (s : Finset I) (h u k w : I → ℤ) (A K U T : ℤ)
    (hk : 0 < K) (uk : U ≤ K) (hu : ∀ i, |u i| ≤ U) (hw : ∀ i, |w i| ≤ U)
    (mh : moment h u K A ≤ T) (mk : moment k w K A ≤ T) :
    |entry s h u k w K| ≤ 2*K*A+2*T+Fintype.card I*max 0 (2*U-K) := by
  linarith only [subsets s h u k w A K hk,cap u K U hk uk hu,cap w K U hk uk hw,mh,mk]

/--
id: F4870
from: [I0691, I0694, F4869, E04897]
keywords: [signed 43 bits, symmetric Gram, numeric width, exact integer test]

At width 1024 and the given energy and digits the symmetric
entries fit signed 43 bits in every subset.
-/
theorem exampleWidth (s : Finset (Fin 1024)) (h u k w : Fin 1024 → ℤ)
    (hu : ∀ i, |u i| ≤ 32767) (hw : ∀ i, |w i| ≤ 32767)
    (mh : |moment h u 32767 (2^26)| ≤ 4096) (mk : |moment k w 32767 (2^26)| ≤ 4096) :
    |entry s h u k w 32767| < 2^42 := by
  have e := bound s h u k w (2^26) 32767 32767 4096 (by decide) le_rfl hu hw
    (abs_le.mp mh).2 (abs_le.mp mk).2
  rw [Fintype.card_fin] at e
  exact e.trans_lt (by decide)

end Akita.SymmetricSums
