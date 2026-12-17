import Akita.CoarseWinner
import Akita.GridPrefix

/-! I0591. Choose a projection at each target after the exact scores are
known. The verifier only checks the resulting integer certificate. -/
namespace Akita.ReadoutGrid
open Finset HeadCover
variable {D : Type*} [Fintype D]

/--
id: F3950
from: [I0591, F0544]
keywords: [integer Cauchy, signed projection, readout radius]

Both sides of the projection bound hold with the same radius. -/
theorem twoSided (w x : D → ℤ) (R X : ℤ) (hr : 0 ≤ R) (hx : 0 ≤ X)
    (hw : HeadCover.sq w ≤ R^2) (hv : HeadCover.sq x ≤ X^2) :
    -(R*X) ≤ dot w x ∧ dot w x ≤ R*X := by
  have h : R^2 * HeadCover.sq x ≤ (R*X)^2 := by
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left hv (sq_nonneg _)
  have neg : HeadCover.sq (fun i => -w i) ≤ R^2 := by
    simpa only [HeadCover.sq, neg_sq] using hw
  have low := HeadCover.bound _ _ _ _ neg (mul_nonneg hr hx) h
  simp only [dot, neg_mul, sum_neg_distrib] at low
  exact ⟨by unfold dot; linarith, HeadCover.bound _ _ _ _ hw (mul_nonneg hr hx) h⟩

/--
id: F3951
from: [I0591, F3950, F0543, F3301]
keywords: [signed displacement, integer floor, exact score, projection error]

The interval has width 2Re with no extra rounding unit even when
the score or threshold is negative. -/
theorem sandwich (w y q : D → ℤ) (s R e T : ℤ)
    (hs : 0 < s) (hr : 0 ≤ R) (he : 0 ≤ e)
    (hw : HeadCover.sq w ≤ R^2) (hy : HeadCover.sq (diff 1 s y q) ≤ (s*e)^2) :
    let z := T/s - R*e - dot w q
    (T - dot w y)/s - 2*R*e ≤ z ∧ z ≤ (T - dot w y)/s := by
  have b := twoSided w _ R (s*e) hr (mul_nonneg hs.le he) hw hy
  rw [HeadCover.error, one_mul] at b
  have lower := (Int.le_ediv_iff_mul_le hs).mp (le_refl (T/s))
  have upper := (Int.le_ediv_iff_mul_le hs).mp (le_refl ((T-dot w y)/s))
  dsimp only
  constructor
  · suffices h : (T-dot w y)/s - R*e + dot w q ≤ T/s by linarith
    rw [Int.le_ediv_iff_mul_le hs]
    linarith only [b.1, upper]
  · rw [Int.le_ediv_iff_mul_le hs]
    linarith only [b.2, lower]

/--
id: F3952
from: [I0591, F3951]
keywords: [score gap, signed high digit, comparison tail, vocabulary]

These implications localize both kinds of edits. Negative raw gaps
force a negative edit independently of the scale. -/
theorem tails (g z s a B : ℤ) (hs : 0 < s)
    (bounds : g/s - 2*a ≤ z ∧ z ≤ g/s) :
    (g < 0 → z < 0) ∧ (z < 0 → g < 2*a*s) ∧
    (B ≤ z → B*s ≤ g) ∧ ((B+2*a)*s ≤ g → B ≤ z) := by
  refine ⟨fun h => bounds.2.trans_lt ?_,fun h => ?_,fun h => ?_,fun h => ?_⟩
  · rwa [Int.ediv_lt_iff_lt_mul hs, zero_mul]
  · rw [← Int.ediv_lt_iff_lt_mul hs]
    omega
  · exact (Int.le_ediv_iff_mul_le hs).mp (h.trans bounds.2)
  · have := (Int.le_ediv_iff_mul_le hs).mpr h
    omega

/--
id: F3953
from: [I0591, F3952]
keywords: [histogram, quantile, positive overflow, grid step]

With the unadjusted width B and positive grid spacing d, the count
in the inclusive histogram tail bounds the count of positive edits.
This guarantee need not hold for a wider heuristic bin. -/
theorem tailBudget {I : Type*} (rows : Finset I) (g z : I → ℤ) (s d k B : ℤ)
    (hs : 0 < s) (hd : 0 < d) (hb : 0 < B) (grid : s = d*k)
    (upper : ∀ i ∈ rows, z i ≤ g i/s) :
    (rows.filter (fun i => B ≤ z i)).card ≤ (rows.filter (fun i => k ≤ g i/(d*B))).card := by
  apply card_le_card
  intro i hi
  obtain ⟨mem,h⟩ := mem_filter.mp hi
  refine mem_filter.mpr ⟨mem,?_⟩
  rw [Int.le_ediv_iff_mul_le (mul_pos hd hb)]
  have v := (Int.le_ediv_iff_mul_le hs).mp (h.trans (upper i mem))
  rw [grid] at v
  linarith only [v]

/--
id: F3954
from: [I0591, F3504, F3767]
keywords: [grid step, Euclidean radius, nearest rounding, final direction]

A lower bound on the chosen step leaves exactly sixteen units of
direction radius for rounding 1024 coordinates. -/
theorem rounded (y : LowEnergy.Row) (s : ℤ) (hs : 0 < s)
    (hy : HeadCover.sq y ≤ (s*1008)^2) :
    HeadCover.sq (DiscreteRadius.code y s) ≤ 1024^2 ∧
    HeadCover.sq (diff 1 s y (DiscreteRadius.code y s)) ≤ (s*16)^2 := by
  refine ⟨GridPrefix.nearestBound y s 1008 hs (by decide) hy, ?_⟩
  have h := DiscreteRadius.loss y s hs
  simp only [HeadCover.sq, diff, one_mul, Residue.energy, DiscreteRadius.error] at h ⊢
  linarith only [h]

/--
id: F3955
from: [I0591, F3950, F0543]
keywords: [signed score, leader, direction bound, high digit capacity]

Bound a raw leader by the verifier's checked short vector and
residual even if the scale was proposed maliciously. -/
theorem leader (w y q : D → ℤ) (s : ℤ) (hs : 0 < s)
    (hw : HeadCover.sq w ≤ 2048^2) (hq : HeadCover.sq q ≤ 1024^2)
    (hy : HeadCover.sq (diff 1 s y q) ≤ (s*16)^2) :
    -(2129920*s) ≤ dot w y ∧ dot w y ≤ 2129920*s := by
  have v := twoSided w q 2048 1024 (by decide) (by decide) hw hq
  have a := twoSided w _ 2048 (s*16) (by decide) (by omega) hw hy
  rw [HeadCover.error,one_mul] at a
  constructor
  · linarith only [a.1,mul_le_mul_of_nonneg_left v.1 hs.le]
  · linarith only [a.2,mul_le_mul_of_nonneg_left v.2 hs.le]

/--
id: F3956
from: [I0591, F3955, F3950]
keywords: [one byte displacement, last leader, top twenty, rounding boundary]

Even at the smallest step the pivot rounding and both projections
leave space in one signed high byte. No assumption on score density
or on the sign of the last leader is needed. -/
theorem byteFits (P s A b : ℤ) (hs : 8192 ≤ s)
    (hp : -(2129920*s) ≤ P ∧ P ≤ 2129920*s)
    (ha : 0 ≤ A ∧ A ≤ 32768)
    (hb : -2097152 ≤ b ∧ b ≤ 2097152) :
    let T := ((P+524288)/1048576)*1048576-524289
    let d := (T/s-A-b)/65536
    (-128:ℤ) ≤ d ∧ d ≤ 127 := by
  intro T d
  have u : P-1048576 ≤ T ∧ T < P := by dsimp [T]; omega
  have p : 0 < s := by omega
  have low : -2130048 ≤ T/s := by rw [Int.le_ediv_iff_mul_le p]; omega
  have high : T/s < 2129921 := by rw [Int.ediv_lt_iff_lt_mul p]; omega
  dsimp [d]
  omega

end Akita.ReadoutGrid
