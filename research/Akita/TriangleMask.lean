import Akita.RatioPartials
import Akita.DirectionCover

/-! I0689. Exact thresholds for a unit reward on finitely many live
positions. The mass target M is the first disallowed output. -/
namespace Akita.TriangleMask
open Finset RatioSupport
variable {I : Type} [Fintype I] [DecidableEq I]

def mark (s : Finset I) (i : I) : ℤ := if i ∈ s then 1 else 0
def chord (d M k : ℤ) := k*(2*M-(k+1)*d)
def fill (s t : Finset I) (j : ℤ) (i : I) := j*mark s i + mark t i

/--
id: F4812
from: [I0278, I0608, I0689, F1880, F1881, F4091, F4805, E04867]
keywords: [integer tangent, live count, partial sum, cost certificate]

A common integer chord prices any selected mass. Coordinates
outside the selection have nonnegative cost.
-/
theorem bound (s : Finset I) (a : I → ℤ) (k : ℤ) :
    chord s.card (dot a (mark s)) k ≤ cost (fun _ => 1) a := by
  have tri (x : ℤ) : 0 ≤ x*(x-1) := by
    rw [← MomentTail.twice]
    exact mul_nonneg (by decide) (MomentTail.pos _)
  have per (i : I) :
      k*(2*(a i*mark s i)-(k+1)*mark s i) ≤ (1:ℤ)^2*(a i*(a i-1)) := by
    unfold mark
    split
    · linarith only [tri (a i-k)]
    · linarith only [tri (a i)]
  have agg := sum_le_sum (s:=univ) fun i _ => per i
  have count : ∑ i, mark s i=(s.card:ℤ) := by simp [mark]
  rw [← mul_sum,sum_sub_distrib,← mul_sum,← mul_sum,count] at agg
  exact agg

/--
id: F4813
from: [I0689, F2229, F4812, E04867, E04869]
keywords: [balanced allocation, ternary support, consecutive magnitudes, exact cost]

Using j and j+1 on the chosen support attains its chord.
-/
theorem pair (s t : Finset I) (j : ℤ) (sub : t ⊆ s) (nn : 0 ≤ j) :
    (∀ i, 0 ≤ fill s t j i) ∧
    dot (fill s t j) (mark s)=s.card*j+t.card ∧
    cost (fun _ => 1) (fill s t j)=chord s.card (s.card*j+t.card) j := by
  have count (u : Finset I) : ∑ i, mark u i=(u.card:ℤ) := by simp [mark]
  have dots (i : I) : fill s t j i * mark s i=j*mark s i+mark t i := by
    by_cases h : i ∈ s
    · simp only [fill,mark,h,ite_true,mul_one]
    · have nt : i ∉ t := fun a => h (sub a)
      simp [fill,mark,h,nt]
  have value (i : I) : (1:ℤ)^2*(fill s t j i*(fill s t j i-1)) =
      j*(j-1)*mark s i+2*j*mark t i := by
    unfold fill mark
    by_cases h : i ∈ t
    · rw [if_pos h,if_pos (sub h)]
      ring
    · rw [if_neg h]
      split <;> ring
  refine ⟨?_,?_,?_⟩
  · intro i
    unfold fill mark
    split_ifs <;> simp <;> omega
  · unfold dot
    simp only [dots,sum_add_distrib,← mul_sum,count]
    ring
  · unfold cost chord
    simp only [value,sum_add_distrib,← mul_sum,count]
    ring

/--
id: F4814
from: [I0545, I0689, F2229, F3669, F4813, E04869]
keywords: [Euclidean division, sharp support, integer partition, balanced filling]

Every positive requested mass on a nonempty support is attained
at the cost of one of its chords.
-/
theorem attain (s : Finset I) (M : ℤ) (pos : 0 < s.card) (hm : 0 < M) :
    ∃ j : ℤ, 0 ≤ j ∧ ∃ a : I → ℤ, (∀ i, 0 ≤ a i) ∧
      dot a (mark s)=M ∧ cost (fun _ => 1) a=chord s.card M j := by
  have ne : 0 < (s.card:ℤ) := by exact_mod_cast pos
  have lim : M < (s.card:ℤ)*(M+1) := by
    nlinarith only [ne,hm]
  obtain ⟨r,j,hr,hj,eq⟩ := (DirectionCover.split _ (M+1) M ne).mp ⟨hm.le,lim⟩
  have small : r.toNat ≤ s.card := by have := hr.2; omega
  obtain ⟨t,sub,n⟩ := exists_subset_card_eq small
  have goal : (s.card:ℤ)*j+t.card=M := by rw [n,Int.toNat_of_nonneg hr.1]; omega
  have ans := pair s t j sub hj.1
  rw [goal] at ans
  exact ⟨j,hj.1,_,ans⟩

/--
id: F4815
from: [I0688, I0689, F4812, E04867, E04869]
keywords: [upper mass, strict capacity, live mask, no overflow]

Any chord exceeding the allowed cost excludes all masses from M on.
-/
theorem capOfChord (s : Finset I) (M Q B k : ℤ) (hq : 0 < Q) (hk : 0 < k)
    (ok : B < Q*chord s.card M k) :
    cap (fun _ => 1) (mark s) Q B (M-1) := by
  intro a _ h
  by_contra! no
  have high : M ≤ dot a (mark s) := by omega
  have pay := bound s a k
  have costle : chord s.card M k ≤ cost (fun _ => 1) a := by
    unfold chord at *
    linarith only [pay,mul_le_mul_of_nonneg_left high hk.le]
  exact (not_le.mpr ok) ((mul_le_mul_of_nonneg_left costle hq.le).trans h)

end Akita.TriangleMask
