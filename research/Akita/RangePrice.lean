import Akita.UniversalAtoms
import Akita.CappedMass

/-! I0678. The oscillation of a real column under a budget of
integer inputs. Prices are exact even with unequal coordinate caps. -/
namespace Akita.RangePrice
open Finset CappedMass UniversalGreedy
variable {I : Type} [Fintype I]

noncomputable def value (x : I → ℤ) (w : I → ℝ) := ∑ i, (x i : ℝ)*w i
noncomputable def upperCost (u : I → ℤ) (w : I → ℝ) (M : ℤ) (t : ℝ) :=
  M*t + ∑ i, (u i : ℝ)*hinge t (w i)
noncomputable def widthCost (u : I → ℤ) (w : I → ℝ) (M : ℤ) (d α : ℝ) :=
  2*(M:ℝ)*α + ∑ i, (u i : ℝ)*hinge α |w i-d|
def spread (u : I → ℤ) (M : ℤ) (w : I → ℝ) (H : ℝ) :=
  ∀ x y, row u M x → row u M y → value x w - value y w ≤ H

/--
id: F4656
from: [I0678, F4617, E04776]
keywords: [rank compression, real scores, integer allocation, occupied cutoff]

Integral ranks let the capped filling lemma use arbitrary real scores.
The smallest occupied level identifies empty and saturated sites.
-/
theorem cutoff (u : I → ℤ) (w : I → ℝ) (M : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (hi : M ≤ ∑ i, u i) :
    ∃ x k, row u M x ∧ 0 < x k ∧ (∀ i, 0 < x i → w k ≤ w i) ∧
      (∀ i, w k < w i → x i = u i) := by
  let below (i : I) := univ.filter fun j => w j ≤ w i
  let rank (i : I) : ℤ := (below i).card
  have order (i j : I) (h : rank i ≤ rank j) : w i ≤ w j := by
    by_contra! gt
    have sub : below j ⊂ below i := by
      refine ⟨fun a ha => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp ha).2.trans gt.le⟩,?_⟩
      intro back
      exact gt.not_ge (mem_filter.mp (back (mem_filter.mpr ⟨mem_univ i,le_rfl⟩))).2
    have lt := card_lt_card sub
    unfold rank at h
    omega
  obtain ⟨x,hx,best⟩ := fill u rank M caps lo.le hi
  let s := univ.filter fun i => 0 < x i
  have hit : s.Nonempty := by
    by_contra empty
    have np (i : I) : x i ≤ 0 := le_of_not_gt fun h =>
      empty ⟨i,mem_filter.mpr ⟨mem_univ _,h⟩⟩
    exact lo.not_ge (hx.2.symm.trans_le (sum_nonpos fun i _ => np i))
  obtain ⟨k,hk,low⟩ := exists_min_image s w hit
  have pos := (mem_filter.mp hk).2
  refine ⟨x,k,hx,pos,fun i h => low i (mem_filter.mpr ⟨mem_univ _,h⟩),?_⟩
  intro i lt
  by_contra no
  exact lt.not_ge (order i k (best k i pos (lt_of_le_of_ne (hx.1 i).2 no)))

/--
id: F4657
from: [I0678, F4616, F4618, F4656, E04776]
keywords: [real dual bound, shifted level, exact projection, saturated tail]

A real level gives an upper bound, with equality at an occupied
cutoff for a full capped row.
-/
theorem priceAt (u x : I → ℤ) (w : I → ℝ) (M : ℤ) (t : ℝ) (h : row u M x) :
    value x w ≤ upperCost u w M t ∧
      ((∀ i, 0 < x i → t ≤ w i) → (∀ i, t < w i → x i = u i) →
        value x w = upperCost u w M t) := by
  unfold value upperCost hinge
  rw [← h.2,Int.cast_sum,sum_mul,← sum_add_distrib]
  constructor
  · refine sum_le_sum fun i _ => ?_
    have a : (0:ℝ) ≤ x i := by exact_mod_cast (h.1 i).1
    have b : (x i:ℝ) ≤ u i := by exact_mod_cast (h.1 i).2
    have c := mul_le_mul_of_nonneg_left (le_max_left (w i-t) 0) a
    have d := mul_le_mul_of_nonneg_right b (le_max_right (w i-t) 0)
    linarith
  · intro low full
    refine sum_congr rfl fun i _ => ?_
    rcases lt_trichotomy (w i) t with lt|eq|gt
    · have z := le_antisymm (le_of_not_gt fun e => lt.not_ge (low i e)) (h.1 i).1
      simp [z,max_eq_right (sub_nonpos.mpr lt.le)]
    · simp [eq]
    · rw [full _ gt,max_eq_left (sub_nonneg.mpr gt.le)]
      ring

/--
id: F4658
from: [I0678, F4656, E04775, E04776]
keywords: [opposite cutoffs, half capacity, threshold separation, overlap]

For mass no larger than half the total capacity the upper occupied
cutoff cannot be below the lower occupied cutoff.
-/
theorem separated (u x y : I → ℤ) (w : I → ℝ) (M : ℤ) (p q : I)
    (half : 2*M ≤ ∑ i, u i) (hx : row u M x) (hy : row u M y) (pos : 0 < x p)
    (high : ∀ i, w p < w i → x i = u i)
    (low : ∀ i, w i < w q → y i = u i) : w q ≤ w p := by
  by_contra! overlap
  have le (i : I) : u i ≤ x i + y i := by
    have a := hx.1 i
    have b := hy.1 i
    rcases lt_or_ge (w p) (w i) with lt|ge
    · rw [high _ lt]
      omega
    rw [low _ (lt_of_le_of_lt ge overlap)]
    omega
  have strict : ∑ i, u i < ∑ i, (x i + y i) := by
    refine sum_lt_sum (fun i _ => le i) ⟨p,mem_univ _,?_⟩
    rw [low _ overlap]
    omega
  rw [sum_add_distrib,hx.2,hy.2] at strict
  omega

/--
id: F4659
from: [I0678, F4657, E04775]
keywords: [two tails, centered absolute deviation, common threshold, range price]

Two one-sided prices symmetric about a chosen center become one
price for absolute deviations at twice the mass.
-/
theorem combine (u : I → ℤ) (w : I → ℝ) (M : ℤ) (d α : ℝ) (ha : 0 ≤ α) :
    upperCost u w M (d+α) + upperCost u (-w) M (α-d) = widthCost u w M d α := by
  unfold upperCost widthCost
  rw [add_add_add_comm,← sum_add_distrib]
  refine congrArg₂ (· + ·) (by ring) (sum_congr rfl fun i _ => ?_)
  rw [← mul_add,Pi.neg_apply]
  congr 1
  unfold hinge
  rcases le_total d (w i) with lo|hi
  · rw [abs_of_nonneg (sub_nonneg.mpr lo),
      max_eq_right (show -w i-(α-d) ≤ 0 by linarith),add_zero]
    congr 1
    ring
  · rw [abs_of_nonpos (sub_nonpos.mpr hi),
      max_eq_right (show w i-(d+α) ≤ 0 by linarith),zero_add]
    congr 1
    ring

/--
id: F4660
from: [I0678, F4657, F4659, E04775]
keywords: [spread bound, arbitrary translation, product difference]

Every center and nonnegative threshold bound every difference of
two products, even when the two rows overlap.
-/
theorem upper (u : I → ℤ) (w : I → ℝ) (M : ℤ) (d α : ℝ) (ha : 0 ≤ α) :
    spread u M w (widthCost u w M d α) := by
  intro x y hx hy
  have h := add_le_add (priceAt u x w M (d+α) hx).1 (priceAt u y (-w) M (α-d) hy).1
  have e : value y (-w) = -value y w := by simp [value]
  rwa [combine _ _ _ _ _ ha,e,← sub_eq_add_neg] at h

/--
id: F4661
from: [I0678, F4656, F4657, F4658, F4659, F4660, E04775, E04776]
keywords: [attained width, paired cutoffs, optimal translation, normalized rows]

The sharp width is attained at the midpoint and half-difference
of two residual entries. Both need only half a fine grid unit.
-/
theorem tight (u : I → ℤ) (w : I → ℝ) (M : ℤ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (half : 2*M ≤ ∑ i, u i) :
    ∃ x y p q, row u M x ∧ row u M y ∧ w q ≤ w p ∧
      value x w - value y w = widthCost u w M ((w p+w q)/2) ((w p-w q)/2) := by
  have hi : M ≤ ∑ i, u i := by omega
  obtain ⟨x,p,hx,pos,ax,bx⟩ := cutoff u w M caps lo hi
  obtain ⟨y,q,hy,_,ay,by'⟩ := cutoff u (-w) M caps lo hi
  have le := separated u x y w M p q half hx hy pos bx
    (fun i h => by' _ (by simpa using h))
  have ha : 0 ≤ (w p-w q)/2 := by linarith
  refine ⟨x,y,p,q,hx,hy,le,?_⟩
  rw [← combine _ _ _ _ _ ha,
    show (w p+w q)/2 + (w p-w q)/2 = w p by ring,
    show (w p-w q)/2 - (w p+w q)/2 = (-w) q by simp; ring,
    ← (priceAt _ _ _ _ _ hx).2 ax bx,← (priceAt _ _ _ _ _ hy).2 ay by']
  simp [value,sub_eq_add_neg]

/--
id: F4662
from: [I0678, F4656, F4660, F4661, E04776]
keywords: [complement row, excess capacity, projection width, total mass]

Replacing x by u−x preserves the entire difference test, so
only the smaller of the mass and its complement is needed.
-/
theorem complement (u : I → ℤ) (w : I → ℝ) (M : ℤ) (H : ℝ) :
    spread u M w H ↔ spread u ((∑ i, u i)-M) w H := by
  have sub (m : ℤ) (x : I → ℤ) (hx : row u m x) : row u ((∑ i, u i)-m) (u-x) := by
    refine ⟨fun i => ?_,by simp [sum_sub_distrib,hx.2]⟩
    have p := hx.1 i
    simp only [Pi.sub_apply]
    omega
  have rev (x : I → ℤ) : value (u-x) w = value u w - value x w := by
    simp [value,sub_mul,sum_sub_distrib]
  constructor
  · intro h x y hx hy
    have h' := h (u-y) (u-x) (by simpa using sub _ y hy) (by simpa using sub _ x hx)
    rw [rev,rev] at h'
    linarith
  · intro h x y hx hy
    have h' := h (u-y) (u-x) (sub _ y hy) (sub _ x hx)
    rw [rev,rev] at h'
    linarith

end Akita.RangePrice
