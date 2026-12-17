import Akita.ReadoutGrid

/-! I0621. Count the cost of both tails before forming a short projection.
Keep the central estimate separate from the deterministic upper bound. -/
namespace Akita.GapTails
open Finset HeadCover

def stop (g c : ℤ) : ℤ :=
  if c=0 then (if g<0 then 0 else 256) else min 256 (max 0 (g/(8192*c)))

def price (p h w j : ℤ) := (if j ≤ p then 5 else 0) + (if h < j then w else 0)

/--
id: F4241
from: [I0621, E04437]
keywords: [integer threshold, clipped histogram, zero radius, inclusive step]

The clamped integer index supports every admissible step. A row with
zero radius and zero gap is nonnegative throughout.
-/
theorem cell (g c j : ℤ) (cc : 0 ≤ c) (live : 1 ≤ j ∧ j ≤ 256) :
    j ≤ stop g c ↔ c ≤ g/(8192*j) := by
  unfold stop
  rw [Int.le_ediv_iff_mul_le (by omega : 0 < 8192*j)]
  by_cases e : c=0
  · rw [if_pos e,e,zero_mul]
    split_ifs <;> omega
  · rw [if_neg e,show c*(8192*j)=j*(8192*c) by ring,
        ← Int.le_ediv_iff_mul_le (by omega : 0 < 8192*c)]
    omega

/--
id: F4242
from: [I0621, F4241]
keywords: [score gap, displacement forecast, signed digit, comparison price]

The two endpoint counts charge exactly the forecast displacement.
The known leaders receive their fixed rebate after summing.
-/
theorem central (g e w j : ℤ) (he : 0 ≤ e) (live : 1 ≤ j ∧ j ≤ 256) :
    let z := g/(8192*j)-e
    price (stop g (65536+e)) (stop g e) w j =
      (if 65536 ≤ z then 5 else 0) + (if z < 0 then w else 0) := by
  have p := cell g (65536+e) j (by omega) live
  have q := cell g e j he live
  dsimp only [price]
  split_ifs <;> omega

/--
id: F4243
from: [I0621, E04437]
keywords: [signed update, one histogram, tail endpoint, discrete derivative]

At the boundary both updates can hit the same bucket.
-/
theorem update (p h w j : ℤ) :
    price p h w (j+1) - price p h w j =
      (if h=j then w else 0) - (if p=j then 5 else 0) := by
  unfold price
  split_ifs <;> omega

/--
id: F4244
from: [I0621, F4243]
keywords: [histogram prefix, signed counts, variable cost, exact argmin]

The step difference is a signed sum of two endpoint multiplicities.
-/
theorem totals {D : Type*} (s : Finset D) (p h : D → ℤ) (w j : ℤ) :
    (∑ i ∈ s, price (p i) (h i) w (j+1)) - (∑ i ∈ s, price (p i) (h i) w j) =
      ((s.filter fun i => h i=j).card:ℤ)*w - ((s.filter fun i => p i=j).card:ℤ)*5 := by
  rw [← sum_sub_distrib]
  simp_rw [update]
  rw [sum_sub_distrib,← sum_filter,← sum_filter]
  simp

/--
id: F4245
from: [I0621, F3951, F4241, E04438]
keywords: [certificate byte bound, Cauchy, omitted positive, exact outsider, step guard]

The asymmetric envelope dominates the actual charge for every accepted
step. It requires the norm certificate even if the price estimate was poor.
-/
theorem safe {D : Type*} [Fintype D] (w y q : D → ℤ) (R e E T j : ℤ)
    (live : 1 ≤ j ∧ j ≤ 256) (hr : 0 ≤ R) (he : 0 ≤ e ∧ e ≤ E)
    (hw : HeadCover.sq w ≤ R^2)
    (hy : HeadCover.sq (diff 1 (8192*j) y q) ≤ (8192*j*e)^2) :
    let z := T/(8192*j)-R*e-dot w q
    let g := T-dot w y
    (65536 ≤ z → j ≤ stop g 65536) ∧ (z < 0 → stop g (2*R*E) < j) ∧
    (if 65536 ≤ z then 5 else 0) + (if z < 0 then 13 else 0) ≤
      price (stop g 65536) (stop g (2*R*E)) 13 j := by
  have h := ReadoutGrid.sandwich w y q (8192*j) R e T (by omega) hr he.1 hw hy
  have t := mul_le_mul_of_nonneg_left he.2 (show 0 ≤ 2*R by omega)
  have p := cell (T-dot w y) 65536 j (by decide) live
  have n := cell (T-dot w y) (2*R*E) j (mul_nonneg (by omega) (by omega)) live
  dsimp only [price] at *
  refine ⟨by omega,by omega,?_⟩
  split_ifs <;> omega


/--
id: F4246
from: [I0621, F4244]
keywords: [histogram argmin, cumulative sum, prefix, signed change, lower endpoint]

The initial mass cancels for any two offsets. A prefix scan starting
at index m therefore preserves the entire ordering, including ties.
-/
theorem scan {D : Type*} (s : Finset D) (p h : D → ℤ) (w m : ℤ) (a b : ℕ) :
    let delta := fun j : ℕ =>
      ((s.filter fun i => h i=m+j).card:ℤ)*w - ((s.filter fun i => p i=m+j).card:ℤ)*5
    (∑ j ∈ range a, delta j) ≤ (∑ j ∈ range b, delta j) ↔
    (∑ i ∈ s, price (p i) (h i) w (m+a)) ≤ ∑ i ∈ s, price (p i) (h i) w (m+b) := by
  intro delta
  have telescope (n : ℕ) : (∑ j ∈ range n, delta j) =
      (∑ i ∈ s, price (p i) (h i) w (m+n)) - ∑ i ∈ s, price (p i) (h i) w m := by
    induction n with
    | zero => simp
    | succ n ih =>
      have t : delta n = (∑ i ∈ s, price (p i) (h i) w (m+n+1)) -
          ∑ i ∈ s, price (p i) (h i) w (m+n) := (totals s p h w (m+n)).symm
      rw [sum_range_succ,ih,t,Nat.cast_succ,← add_assoc m]
      omega
  rw [telescope,telescope,sub_le_sub_iff_right]

end Akita.GapTails
