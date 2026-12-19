import Akita.Q4RetryLaw

/-! I0817. A bucket specifies one checkpoint key and the
fixed complement of its subtree. All tables with the same
selected bucket lie in its resampling domain. -/
namespace Akita.Q4Reference
open Q4RetryLaw Finset
open scoped Classical
noncomputable section

structure Law (Ω Y : Type) [Fintype Y] where
  success : Ω → ℝ
  ordinary : Ω → Y → ℝ
  nn : ∀ x y, 0≤ordinary x y
  sum : ∀ x, ∑ y, ordinary x y≤success x
  prob : ∀ x, success x≤1

structure Split (Ω B : Type) where
  selected : Ω → B
  vary : B → Finset Ω
  own : ∀ x, x ∈ vary (selected x)

variable {Ω B W Y : Type} [Fintype W] [Fintype Y]
  (p : Law Ω Y) (u : Split Ω B) (cand : Y → W)

def shares (x : Ω) (w : W) := ∑ y, if cand y=w then p.ordinary x y else 0

/--
id: F6832
from: [I0817, F6828]
keywords: [finite distribution, comparison outcome, decoded candidate]

Ordinary outcomes can share a candidate. Comparisons
contribute only to the probability of success.
-/
theorem pool (x : Ω) : (∀ w, 0≤shares p cand x w) ∧
    ∑ w, shares p cand x w≤p.success x ∧ 0≤p.success x := by
  refine ⟨fun w => sum_nonneg fun y _ => by split;exact p.nn _ _;exact le_rfl,?_,
    (sum_nonneg fun y _ => p.nn x y).trans (p.sum x)⟩
  unfold shares
  rw [sum_comm]
  simpa only [sum_ite_eq,mem_univ,if_true] using p.sum x

def selected (b : B) := (u.vary b).filter fun x => u.selected x=b

def attempts (b : B) : Trial W where
  p := (∑ x ∈ selected u b, p.success x)/(u.vary b).card
  q w := (∑ x ∈ selected u b, shares p cand x w)/(u.vary b).card
  pos w := div_nonneg (sum_nonneg fun x _ => (pool p cand x).1 w) (by positivity)
  cap := by
    have e : (∑ x ∈ selected u b, p.success x)≤((u.vary b).card:ℝ) := by
      apply (sum_le_sum (s:=selected u b) fun x _ => p.prob x).trans
      rw [sum_const,nsmul_one]
      exact_mod_cast card_le_card (filter_subset _ _)
    exact (div_le_div_of_nonneg_right e (by positivity)).trans (div_self_le_one _)
  sum := by
    rw [← sum_div,sum_comm]
    exact div_le_div_of_nonneg_right
      (sum_le_sum fun x _ => (pool p cand x).2.1) (by positivity)

/--
id: F6833
from: [I0817, F6830, F6832]
keywords: [positive support, selected index, retry termination]

Any table with a positive successful continuation suffices
for the selected key to have positive retry probability.
-/
theorem possible (x : Ω) (e : 0<p.success x) :
    0<(attempts p u cand (u.selected x)).p := by
  have m : x ∈ selected u (u.selected x) := mem_filter.mpr ⟨u.own x,rfl⟩
  exact div_pos (e.trans_le (single_le_sum
    (fun i _ => (pool p cand i).2.2) m))
      (Nat.cast_pos.mpr (card_pos.mpr ⟨x,u.own x⟩))

def keep : Law Ω Y where
  success := p.success
  ordinary x y := p.ordinary x y*ref (attempts p u cand (u.selected x)) (cand y)
  nn x y := mul_nonneg (p.nn x y) ((mass _).1 _)
  sum x := (sum_le_sum fun y _ =>
    mul_le_of_le_one_right (p.nn x y) (cap _ _)).trans (p.sum x)
  prob := p.prob

/--
id: F6834
from: [I0817, F6829, F6830, F6833, E05798]
keywords: [retained original path, comparison on difference, second checkpoint]

Retry does not change total success. Every old ordinary
certificate can only lose mass to comparisons.
-/
theorem subset (x : Ω) : (keep p u cand).success x=p.success x ∧
    ∀ y, (keep p u cand).ordinary x y≤p.ordinary x y :=
  ⟨rfl,fun y => mul_le_of_le_one_right (p.nn x y) (cap _ _)⟩

end
end Akita.Q4Reference
