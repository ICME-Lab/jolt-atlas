import Akita.RatioDown

/-! I0688. Two nonnegative problems give the exact signed support. -/
namespace Akita.RatioSupport
open Finset RatioGrid RatioShell RatioDown
variable {I : Type} [Fintype I]

def cost (m a : I → ℤ) := ∑ i, (m i)^2*(a i*(a i-1))
def mag (h : I → ℤ) := fun i => |h i|
def plus (w : I → ℤ) := fun i => max (w i) 0
def dot (a w : I → ℤ) := ∑ i, a i*w i
def cap (m v : I → ℤ) (Q B H : ℤ) :=
  ∀ a : I → ℤ, (∀ i, 0 ≤ a i) → Q*cost m a ≤ B → dot a v ≤ H
def test (m w : I → ℤ) (P Q H : ℤ) :=
  cap m (mag w) Q (P-1) H ∧ cap m (plus w) Q P H

/--
id: F4805
from: [I0687, I0688, F1881, F4795, E04853]
keywords: [triangular cost, absolute magnitude, direction energy]

The weighted triangular cost equals the lower energy of any signed code.
-/
theorem triangular (m h : I → ℤ) : cost m (mag h)=lower m h := by
  simp only [cost,mag,lower,S,RatioDirection.norm,out,L,← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sub,← pow_two (|h i|),sq_abs]
  ring

/--
id: F4806
from: [I0688, F4804, E04861, E04864]
keywords: [orthant extension, signed support, attainable objective, nonnegative cap]

A full-sum cap on attainable words also bounds any sign-aligned
vector satisfying the lower condition, including the all-zero vector.
-/
theorem aligned (m w h : I → ℤ) (P Q H : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (hh : 0 ≤ H)
    (ok : ∀ z, attainable m z P Q → dot z w ≤ H)
    (cheap : Q*lower m h ≤ P) (neg : ∀ i, h i < 0 → Q*lower m h < P)
    (sign : ∀ i, 0 ≤ h i*w i) : dot h w ≤ H := by
  by_cases nz : ∃ i, h i ≠ 0
  · obtain ⟨z,hz,mv⟩ := RatioDown.extend m h P Q hm hp hq nz cheap neg
    apply le_trans _ (ok z hz)
    refine sum_le_sum fun i _ => ?_
    rcases lt_trichotomy (h i) 0 with a|a|a
    · have wn : w i ≤ 0 := le_of_not_gt fun p =>
        (not_lt.mpr (sign i)) (mul_neg_of_neg_of_pos a p)
      exact mul_le_mul_of_nonpos_right ((mv i).2.1 a) wn
    · rw [a,(mv i).2.2 a]
    · exact mul_le_mul_of_nonneg_right ((mv i).1 a)
        (nonneg_of_mul_nonneg_right (sign i) a)
  · push Not at nz
    simpa [dot,nz] using hh

/--
id: F4807
from: [I0688, F1880, F1881, F4805, F4806, E04853, E04864]
keywords: [strict budget, positive part, absolute weight, necessary support]

The full-sum bound implies both magnitude tests. At strict budget
match all signs. At equality discard the negative coefficients.
-/
theorem necessary (m w : I → ℤ) (P Q H : ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (hh : 0 ≤ H)
    (ok : ∀ z, attainable m z P Q → dot z w ≤ H) : test m w P Q H := by
  constructor
  · intro a nn bd
    let h := fun i => if w i < 0 then -a i else a i
    have absEq : mag h=a := by
      funext i
      unfold mag h
      split <;> simp [abs_of_nonneg (nn i)]
    have lt : Q*lower m h < P := by rw [← triangular,absEq]; omega
    have same (i : I) : h i*w i=a i*mag w i := by
      unfold h mag
      split
      · next l => rw [abs_of_neg l,neg_mul,mul_neg]
      · next l => rw [abs_of_nonneg (not_lt.mp l)]
    have sign (i : I) : 0 ≤ h i*w i := by rw [same]; exact mul_nonneg (nn i) (abs_nonneg _)
    have pass := aligned _ _ _ _ _ _ hm hp hq hh ok lt.le (fun _ _ => lt) sign
    simpa only [dot,same] using pass
  · intro a nn bd
    let h := fun i => if w i < 0 then 0 else a i
    have ge (i : I) : 0 ≤ h i := by unfold h; split; exact le_rfl; exact nn i
    have low : cost m (mag h) ≤ cost m a := by
      refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
      unfold mag
      rw [abs_of_nonneg (ge i)]
      unfold h
      split
      · rw [zero_mul,← MomentTail.twice]
        exact mul_nonneg (by decide) (MomentTail.pos _)
      · exact le_rfl
    rw [triangular] at low
    have same (i : I) : h i*w i=a i*plus w i := by
      unfold h plus
      split
      · next l => rw [max_eq_right l.le,zero_mul,mul_zero]
      · next l => rw [max_eq_left (not_lt.mp l)]
    have sign (i : I) : 0 ≤ h i*w i := by rw [same]; exact mul_nonneg (nn i) (le_max_right _ _)
    have pass := aligned _ _ _ _ _ _ hm hp hq hh ok
      ((mul_le_mul_of_nonneg_left low hq.le).trans bd)
      (fun i k => absurd k (not_lt.mpr (ge i))) sign
    simpa only [dot,same] using pass

end Akita.RatioSupport
