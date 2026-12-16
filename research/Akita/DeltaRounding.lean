import Akita.DeltaScan
import Akita.SharedFibers

/-! I0396. Two bounded writes before one elementwise rounding. -/
namespace Akita.DeltaRounding
open Finset Module
noncomputable section
abbrev Lane := Fin 128

def input (i j : Lane) : ℤ := i.val * 1 + 1 * (128 - (j.val : ℤ))
def rounded (i j : Lane) := (input i j + 128) / 256
def rem (i j : Lane) := input i j - 256 * rounded i j
def prev (i : Lane) : Lane := if i = 0 then 127 else ⟨i.val-1,by omega⟩
def mass (i : Lane) : ℤ := if i = 0 then 129 else 1

/--
id: F2668
from: [I0396, O0132, E02778]
keywords: [Gated DeltaNet, rounding, two outer products, low-bit, lower triangle]

The two outer products have factors between zero and 128.
Their sum rounds to the inclusive lower triangle. -/
theorem triangle (i j : Lane) :
    1 ≤ input i j ∧ input i j ≤ 255 ∧
    rounded i j = (if j ≤ i then 1 else 0) ∧ -128 ≤ rem i j ∧ rem i j < 128 := by
  unfold rem rounded input
  simp only [mul_one,one_mul,Fin.le_def]
  split <;> omega

/--
id: F2669
from: [I0396, F2668, E02778]
keywords: [circulant difference, centered remainder, rank, low-bit]

Successive row differences of the rounding error recover
a diagonal with a rank-one correction. -/
theorem difference (i j : Lane) :
    rem i j - rem (prev i) j = mass i - (if j=i then 256 else 0) := by
  unfold prev mass
  by_cases h : i = 0
  · subst i
    simp only [if_true,rem,(triangle _ _).2.2.1,input,mul_one,one_mul,Fin.le_def,Fin.ext_iff,Fin.val_zero]
    norm_num
    split_ifs <;> omega
  · simp only [h,if_false,rem,(triangle _ _).2.2.1,input,mul_one,one_mul,Fin.le_def,Fin.ext_iff]
    have hi : i.val ≠ 0 := fun eq => h (Fin.ext eq)
    split_ifs <;> omega

set_option maxRecDepth 8192 in
/--
id: F2670
from: [I0396, F2669, E02778]
keywords: [centered remainder, first row, integer certificate]

The exceptional row does not annihilate the correction vector. -/
theorem anchor : (∑ j, rem 0 j * mass j) = -8384 := by
  decide +kernel

variable (F : Type*) [Field F]

def matrix (p : Lane → Lane → ℤ) : Matrix Lane Lane F := Matrix.of fun i j => (p i j : F)

/--
id: F2671
from: [I0396, F2668, E02778]
keywords: [rank jump, quantization, triangular matrix, state update]

The rounded output has rank 128 over every field. -/
theorem roundedRank : (matrix F rounded).rank = 128 := by
  have inj : Function.Injective (matrix F rounded).mulVecLin := by
    apply (injective_iff_map_eq_zero _).mpr
    intro x hx
    have row (i : Lane) : (∑ j, if j ≤ i then x j else 0) = 0 := by
      have h := congrFun hx i
      change (∑ j, (rounded i j : F)*x j) = 0 at h
      simpa [(triangle _ _).2.2.1,ite_mul] using h
    funext i
    by_cases h : i = 0
    · subst i
      simpa using row 0
    have aux (j : Lane) : (if j ≤ i then x j else 0) - (if j ≤ prev i then x j else 0) =
        (if j=i then x j else 0) := by
      simp only [prev,h,if_false,Fin.le_def,Fin.ext_iff]
      have hi : i.val ≠ 0 := fun eq => h (Fin.ext eq)
      split_ifs <;> first | omega | ring
    have e := sub_eq_zero.mpr ((row i).trans (row (prev i)).symm)
    rw [← sum_sub_distrib] at e
    simpa [aux] using e
  rw [Matrix.rank,LinearMap.finrank_range_of_inj inj,finrank_pi,Fintype.card_fin]

set_option maxRecDepth 8192 in
/--
id: F2672
from: [I0396, F2669, F2670, F2671, E02778]
keywords: [full rank, centered residue, low-rank update, quantization]

Even the remainder has full rank away from the exceptional
characteristics. No bound on a nonlinear encoding follows. -/
theorem remRank (nz : (256 : F) ≠ 0) (ok : (8384 : F) ≠ 0) :
    (matrix F rem).rank = 128 := by
  have inj : Function.Injective (matrix F rem).mulVecLin := by
    apply (injective_iff_map_eq_zero _).mpr
    intro x hx
    have row (i : Lane) : (∑ j, (rem i j : F)*x j) = 0 := congrFun hx i
    have eq (i : Lane) : 256*x i = (mass i : F) * ∑ j, x j := by
      have e := sub_eq_zero.mpr ((row i).trans (row (prev i)).symm)
      have H (j : Lane) : (rem i j : F) - (rem (prev i) j : F) =
          (mass i : F) - (if j=i then 256 else 0) := by
        have d := congrArg (Int.cast (R:=F)) (difference i j)
        simpa only [Int.cast_sub,Int.cast_ite,Int.cast_ofNat,Int.cast_zero] using d
      rw [← sum_sub_distrib] at e
      simp only [← sub_mul,H] at e
      simp only [sub_mul,ite_mul,zero_mul,sum_sub_distrib] at e
      simpa [mul_sum] using (sub_eq_zero.mp e).symm
    have E : (-8384:F) * ∑ j, x j = 0 := by
      have M : (∑ j, (rem 0 j : F) * (mass j : F)) = -8384 := by
        have d := congrArg (Int.cast (R:=F)) anchor
        simpa only [Int.cast_sum,Int.cast_mul,Int.cast_neg,Int.cast_ofNat] using d
      rw [← M,sum_mul,← show (256:F)*0=0 from mul_zero _]
      conv => rhs; rw [← row 0,mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [mul_assoc,← eq]
      ring
    have z := (mul_eq_zero.mp E).resolve_left (neg_ne_zero.mpr ok)
    funext i
    exact (mul_eq_zero.mp ((eq i).trans (by rw [z,mul_zero]))).resolve_left nz
  rw [Matrix.rank,LinearMap.finrank_range_of_inj inj,finrank_pi,Fintype.card_fin]

end
end Akita.DeltaRounding
