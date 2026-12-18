import Akita.RatioReach
import Akita.MomentTail

/-! I0687. Domination within each signed orthant does not require
filling the gap to the upper shell by enumeration. -/
namespace Akita.RatioDown
open Finset RatioDirection RatioGrid RatioShell RatioReach
variable {I : Type} [Fintype I]

def move (h z : ℤ) := (0 < h → h ≤ z) ∧ (h < 0 → z ≤ h) ∧ (h = 0 → z = 0)
def trial (m h : I → ℤ) := source m h 2 (-1)

/--
id: F4801
from: [I0278, I0687, F1880, F1881, F4755, E04861]
keywords: [inward boundary, triangular numbers, signed input, maximum score]

At the trial scale two, the lower triangular cost upper bounds
the parametric score of every competitor.
-/
theorem test (m h z : I → ℤ) :
    num (trial m h) (out m z) ≤ 2*(lower m h+S m z) := by
  unfold num lower L S RatioDirection.norm
  simp only [← sum_sub_distrib,← sum_add_distrib]
  apply mul_le_mul_of_nonneg_left _ (by decide)
  refine sum_le_sum fun i _ => ?_
  have tri (t : ℤ) : 0 ≤ (m i)^2*(t*(t-1)) := by
    rw [← MomentTail.twice]
    exact mul_nonneg (sq_nonneg _) (mul_nonneg (by decide) (MomentTail.pos _))
  unfold out trial source side
  rcases lt_trichotomy (h i) 0 with a|a|a
  · rw [if_pos a,abs_of_neg a]
    linarith only [tri (z i-h i)]
  · simpa [a] using sq_nonneg (m i*z i)
  · rw [if_neg (not_lt.mpr a.le),if_pos a,abs_of_pos a]
    linarith only [tri (h i-z i)]

omit [Fintype I] in
/--
id: F4802
from: [I0687, F3039, F4797, E04861]
keywords: [scale comparison, signed domination, lower tie, orthant]

Below scale two the trial input cannot round to a smaller
magnitude, and zero remains zero.
-/
theorem grows (m h z p q : ℤ) (hm : 0 < m) (hp : 0 < p)
    (less : p < 2*q)
    (ok : RadiusCrossing.rn (q*(m*(2*h+(-1)*side h))) (p*m)=z) : move h z := by
  have b := (RadiusCrossing.nearest _ _ _ (mul_pos hp hm)).mp ok
  have pm := mul_pos hp hm
  refine ⟨?_,?_,?_⟩
  · intro a
    by_contra! bad
    rw [side,if_neg (not_lt.mpr a.le),if_pos a] at b
    have lt := mul_lt_mul_of_pos_right less (mul_pos hm (show 0 < 2*h-1 by omega))
    have le := mul_le_mul_of_nonneg_left (show z ≤ h-1 by omega) pm.le
    linarith only [lt,le,b.2]
  · intro a
    by_contra! bad
    rw [side,if_pos a] at b
    have lt := mul_lt_mul_of_pos_right less (mul_pos hm (show 0 < -2*h-1 by omega))
    have le := mul_le_mul_of_nonneg_left (show h+1 ≤ z by omega) pm.le
    linarith only [lt,le,b.1]
  · rintro rfl
    have z0 : RadiusCrossing.rn (q*(m*(2*0+(-1)*side 0))) (p*m)=0 := by
      rw [RadiusCrossing.nearest _ _ _ pm]
      simp [side]
      omega
    exact ok.symm.trans z0

/--
id: F4803
from: [I0687, F4791, F4801, F4802, E04861]
keywords: [strict budget, attainable enlargement, triangular cost, sign preservation]

Any nonzero vector with strict lower budget can be enlarged
within its own signed support to a reachable output.
-/
theorem strict (m h : I → ℤ) (P Q : ℤ) (hm : ∀ i, 0 < m i) (hp : 0 < P)
    (hq : 0 < Q) (nz : ∃ i, h i ≠ 0) (cheap : Q*lower m h < P) :
    ∃ z, attainable m z P Q ∧ ∀ i, move (h i) (z i) := by
  have live : ∃ i, trial m h i ≠ 0 := by
    obtain ⟨i,ne⟩ := nz
    refine ⟨i,mul_ne_zero (hm i).ne' ?_⟩
    unfold side
    split_ifs <;> omega
  obtain ⟨z,⟨p,q,c⟩,_⟩ := RatioPrecision.canonical (trial m h) hm hp hq live
  have positive : 0 < P+Q*S m z := by
    unfold S RatioDirection.norm
    positivity
  have less : p < 2*q := by
    have td := mul_le_mul_of_nonneg_left (test m h z) (mul_pos c.2.1 hq).le
    have grow := mul_lt_mul_of_pos_left cheap c.2.1
    have eq : q*Q*num (trial m h) (out m z)=p*(P+Q*S m z) := c.2.2.1
    apply lt_of_mul_lt_mul_right _ positive.le
    linarith only [td,grow,eq]
  exact ⟨z,⟨_,_,_,c⟩,fun i => grows _ _ _ _ _ (hm i) c.1 less
    (congrFun c.2.2.2 i)⟩

/--
id: F4804
from: [I0687, F4800, F4803, E04853, E04861]
keywords: [closed face, upper budget elimination, sign-preserving extension, signed orthant]

At exact budget only nonnegative words are admitted. In that case
the vector itself is attainable. Thus no upper test is needed here.
-/
theorem extend (m h : I → ℤ) (P Q : ℤ) (hm : ∀ i, 0 < m i) (hp : 0 < P)
    (hq : 0 < Q) (nz : ∃ i, h i ≠ 0)
    (cheap : Q*lower m h ≤ P) (neg : ∀ i, h i < 0 → Q*lower m h < P) :
    ∃ z, attainable m z P Q ∧ ∀ i, move (h i) (z i) := by
  rcases cheap.eq_or_lt with eq|lt
  · have pos : 0 < L m h := by
      obtain ⟨i,hi⟩ := nz
      exact sum_pos' (fun _ _ => by positivity)
        ⟨i,mem_univ i,mul_pos (by have := hm i; positivity) (abs_pos.mpr hi)⟩
    have hi : P < Q*RatioShell.upper m h := by
      unfold lower at eq
      unfold RatioShell.upper
      linarith only [eq,mul_pos hq pos]
    refine ⟨h,(RatioReach.image _ _ _ _ hm hp hq).mpr ⟨cheap,hi.le,neg,fun _ _ => hi⟩,?_⟩
    exact fun _ => ⟨fun _ => le_rfl,fun _ => le_rfl,id⟩
  · exact strict _ _ _ _ hm hp hq nz lt

end Akita.RatioDown
