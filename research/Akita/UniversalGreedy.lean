import Akita.MassPrices

/-! I0676. One allocation minimizes all hinge sums when residuals
and benefits of another unit have the same order. -/
namespace Akita.UniversalGreedy
open Finset
variable {I : Type}

def falls (r : I → ℕ → ℝ) := ∀ i n, r i (n+1) ≤ r i n
def orders (r w : I → ℕ → ℝ) :=
  ∀ i j n m, r i n ≤ r j m → w i n - w i (n+1) ≤ w j m - w j (m+1)
def frontier (r : I → ℕ → ℝ) (n : I → ℕ) :=
  ∀ i j, 0 < n j → r i (n i) ≤ r j (n j-1)

noncomputable def hinge (t a : ℝ) := max (a-t) 0

/--
id: F4636
from: [I0676, F2719, F2723, E04767, E04768]
keywords: [nonexpansive residual, ordered gain, diminishing returns, common scalar update]

A common nonexpansive update orders marginal gains even across
different coordinates. Only nonnegative arguments are relevant.
-/
theorem lipschitz (r : I → ℕ → ℝ) (T : ℝ → ℝ) (nn : ∀ i n, 0 ≤ r i n)
    (step : ∀ i n, r i (n+1) = T (r i n)) (small : ∀ a, 0 ≤ a → T a ≤ a)
    (stable : ∀ a b, 0 ≤ a → 0 ≤ b → |T a-T b| ≤ |a-b|) :
    falls r ∧ orders r r := by
  constructor
  · intro i n
    rw [step]
    exact small _ (nn _ _)
  · intro i j n m le
    rw [step,step]
    have h := (le_abs_self _).trans (stable _ _ (nn j m) (nn i n))
    rw [abs_of_nonneg (sub_nonneg.mpr le)] at h
    linarith

/--
id: F4637
from: [I0676, E04767]
keywords: [hinge gain, residual threshold, common order, positive excess]

Clipping every loss at the same threshold preserves the ordering
of improvements by current residual, including all ties.
-/
theorem clipped (r : I → ℕ → ℝ) (down : falls r) (ord : orders r r) (t : ℝ) :
    falls (fun i n => hinge t (r i n)) ∧ orders r (fun i n => hinge t (r i n)) := by
  have diff (i : I) (n : ℕ) :
      hinge t (r i n) - hinge t (r i (n+1)) =
        min (hinge t (r i n)) (r i n - r i (n+1)) := by
    have h := down i n
    unfold hinge
    rcases le_total t (r i (n+1)) with lo|hi
    · rw [max_eq_left (sub_nonneg.mpr (lo.trans h)),max_eq_left (sub_nonneg.mpr lo),
        min_eq_right (by linarith)]
      ring
    · rw [max_eq_right (sub_nonpos.mpr hi),sub_zero,
        min_eq_left (max_le (by linarith) (by linarith))]
  constructor
  · intro i n
    exact max_le_max (sub_le_sub_right (down i n) t) le_rfl
  · intro i j n m h
    dsimp only
    rw [diff,diff]
    exact min_le_min (max_le_max (sub_le_sub_right h t) le_rfl) (ord i j n m h)

/--
id: F4638
from: [I0676, F4617, E04767]
keywords: [greedy prefix, largest residual, tie breaking, budget frontier]

One more unit at any largest current residual preserves the
comparison between every unused and every last used level.
-/
theorem advance [DecidableEq I] (r : I → ℕ → ℝ) (down : falls r)
    (n : I → ℕ) (hn : frontier r n) (k : I) (top : ∀ i, r i (n i) ≤ r k (n k)) :
    frontier r (fun i => n i + if i=k then 1 else 0) := by
  intro i j pos
  have d : r i (n i + if i=k then 1 else 0) ≤ r i (n i) := by
    split
    · exact down i _
    · exact le_rfl
  apply d.trans
  by_cases eq : j=k
  · subst j
    simpa using top i
  · simpa [eq] using hn i j (by simpa [eq] using pos)

variable [Fintype I] [Nonempty I]

/--
id: F4639
from: [I0676, F4638, E04767]
keywords: [unit budget, simultaneous frontier, allocation existence]

Every integer budget admits an allocation ordered by residual.
A zero-benefit step may leave the realized code cost smaller.
-/
theorem allocate (r : I → ℕ → ℝ) (down : falls r) (C : ℕ) :
    ∃ n : I → ℕ, ∑ i, n i = C ∧ frontier r n := by
  classical
  induction C with
  | zero =>
    exact ⟨fun _ => 0,by simp,fun _ _ h => (lt_irrefl _ h).elim⟩
  | succ m ih =>
    obtain ⟨n,total,order⟩ := ih
    obtain ⟨k,_,top⟩ := exists_max_image univ (fun i => r i (n i)) univ_nonempty
    exact ⟨_,by simp [sum_add_distrib,total],advance r down n order k fun i => top i (mem_univ i)⟩

/--
id: F4640
from: [I0676, F2729, E04767, E04768]
keywords: [joint optimality, ordered gains, discrete price, resource allocation]

For every other decreasing cost with gains ordered by the same
residuals, an ordered allocation minimizes the sum.
-/
theorem optimal (r w : I → ℕ → ℝ) (down : falls r) (wd : falls w)
    (ord : orders r w) (n m : I → ℕ) (hn : frontier r n) (budget : ∑ i, m i ≤ ∑ i, n i) :
    ∑ i, w i (n i) ≤ ∑ i, w i (m i) := by
  obtain ⟨k,_,top⟩ := exists_max_image univ (fun i => r i (n i)) univ_nonempty
  have d (i : I) : Antitone (fun j => w i j - w i (j+1)) :=
    antitone_nat_of_succ_le fun j => ord i i _ _ (down i j)
  exact MassPrices.total w d _ (sub_nonneg.mpr (wd k (n k))) n m _
    (fun i => ord i k _ _ (top i (mem_univ _)))
    (fun j pos => by simpa only [Nat.sub_add_cancel pos] using ord k j _ _ (hn k j pos)) (.inr rfl) budget

def weak (a b : I → ℝ) := ∀ t : ℝ, ∑ i, hinge t (a i) ≤ ∑ i, hinge t (b i)

/--
id: F4641
from: [I0676, F4637, F4640, E04767, E04768]
keywords: [weak submajorization, hinge ordering, simultaneous tail control]

The same allocation minimizes every sum of threshold excesses.
-/
theorem universal (r : I → ℕ → ℝ) (down : falls r) (ord : orders r r)
    (n m : I → ℕ) (hn : frontier r n) (budget : ∑ i, m i ≤ ∑ i, n i) :
    weak (fun i => r i (n i)) (fun i => r i (m i)) := by
  intro t
  exact optimal _ _ down (clipped r down ord t).1 (clipped r down ord t).2 n m hn budget

end Akita.UniversalGreedy
