import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! I0659. Keep a possibly translated projection in squared units until
the integer decision. Neither the center nor the scale is a field lift. -/
namespace Akita.CenteredLift
open Finset

section Geometry
variable {I R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]

/--
id: F4507
from: [I0659, F1114, F2885, F3020, F3028, F3100, F3307, E04693]
keywords: [transformed projection, centered square, Cauchy-Schwarz, scaled dot product]

The bounded linear forms can differ from the original inputs. The
two squared budgets need not themselves be squares.
-/
theorem project (s : Finset I) (x y : I → R) (z q t U V : R)
    (rep : q*z-t = ∑ i ∈ s, x i*y i)
    (left : ∑ i ∈ s, x i^2 ≤ U) (right : ∑ i ∈ s, y i^2 ≤ V) :
    (q*z-t)^2 ≤ U*V := by
  rw [rep]
  exact (sum_mul_sq_le_sq_mul_sq s x y).trans
    (mul_le_mul left right (sum_nonneg fun _ _ => sq_nonneg _)
      ((sum_nonneg fun _ _ => sq_nonneg _).trans left))

/--
id: F4508
from: [I0659, F4507]
keywords: [inner product, two norm budgets, real radius, integer radius]

A single ordered-ring proof works for both real and integer rows.
-/
theorem radii (s : Finset I) (x y : I → R) (a b : R) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (left : ∑ i ∈ s, x i^2 ≤ a^2) (right : ∑ i ∈ s, y i^2 ≤ b^2) :
    |∑ i ∈ s, x i*y i| ≤ a*b := by
  have h := project s x y (∑ i ∈ s, x i*y i) 1 0 _ _ (by simp) left right
  rw [one_mul,sub_zero,← mul_pow,sq_le_sq,abs_of_nonneg (mul_nonneg ha hb)] at h
  exact h

end Geometry

/--
id: F4509
from: [I0659, F3020, F4425, F4507]
keywords: [last square, integer cutoff, rational coefficient, strict comparison]

A strict next-square test suffices after clearing the denominator.
The threshold m applies to the unscaled integer.
-/
theorem cutoff (z q H m : ℤ) (hq : 0 < q) (hm : 0 ≤ m)
    (cap : (q*z)^2 ≤ H) (limit : H < (q*(m+1))^2) : |z| ≤ m := by
  have h := sq_lt_sq.mp (cap.trans_lt limit)
  rw [abs_mul, abs_of_pos hq, abs_of_pos (mul_pos hq (by omega))] at h
  exact Int.lt_add_one_iff.mp (lt_of_mul_lt_mul_left h hq.le)

/--
id: F4510
from: [I0659, F0058, F3197, F4422, E04694]
keywords: [modular equality, signed distance, rational center, no wrap, integer lift]

The two distances to a shared rational center can be budgeted
asymmetrically. The congruence concerns the unscaled integers.
-/
theorem distance {p : ℕ} (z r q t : ℤ) (hq : 0 < q)
    (eq : (z : ZMod p) = (r : ZMod p))
    (space : |q*z-t| + |q*r-t| < q*p) : z = r := by
  have hd := (ZMod.intCast_eq_intCast_iff_dvd_sub z r p).mp eq
  have gap : |r-z| < p := by
    apply lt_of_mul_lt_mul_left _ hq.le
    calc
      q*|r-z| = |(q*r-t)-(q*z-t)| := by
        rw [show q*r-t-(q*z-t)=q*(r-z) by ring,abs_mul,abs_of_pos hq]
      _ ≤ |q*r-t|+|q*z-t| := abs_sub ..
      _ < q*p := by rw [add_comm]; exact space
  exact (sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hd (by
    rw [← Int.ofNat_lt]
    simpa using gap))).symm

/--
id: F4511
from: [I0659, F4510, E04694]
keywords: [conditional lift, translated interval, squared radius, neighboring residue]

The candidate need not have a separate feasibility proof. Its
distance to the center and the true squared budget suffice.
-/
theorem lift {p : ℕ} (z r q t H : ℤ) (hq : 0 < q)
    (eq : (z : ZMod p) = (r : ZMod p)) (budget : (q*z-t)^2 ≤ H)
    (inside : |q*r-t| < q*p) (space : H < (q*p-|q*r-t|)^2) : z = r := by
  have h := sq_lt_sq.mp (budget.trans_lt space)
  rw [abs_of_pos (sub_pos.mpr inside)] at h
  exact distance z r q t hq eq (lt_sub_iff_add_lt.mp h)

/--
id: F4512
from: [I0659, F4511, E04694]
keywords: [uniqueness criterion, closest alternative, arithmetic progression, exact threshold]

For a feasible candidate these inequalities are necessary too.
A tie at either neighbor prevents unique recovery.
-/
theorem unique_iff {p : ℕ} (r q t H : ℤ) (hp : 0 < p) (hq : 0 < q)
    (fit : (q*r-t)^2 ≤ H) :
    (∀ z : ℤ, (z : ZMod p) = (r : ZMod p) → (q*z-t)^2 ≤ H → z = r) ↔
      |q*r-t| < q*p ∧ H < (q*p-|q*r-t|)^2 := by
  refine ⟨fun only => ?_,fun h z eq b => lift z r q t H hq eq b h.1 h.2⟩
  have away (z : ℤ) (eq : (z : ZMod p) = (r : ZMod p)) (ne : z ≠ r) :
      H < (q*z-t)^2 := lt_of_not_ge fun le => ne (only z eq le)
  have strict : H < (q*p-|q*r-t|)^2 := by
    rcases le_total 0 (q*r-t) with h|h
    · rw [abs_of_nonneg h,show q*p-(q*r-t) = -(q*(r-p)-t) by ring,neg_sq]
      exact away (r-p) (by simp) (by omega)
    · rw [abs_of_nonpos h,show q*p- -(q*r-t) = q*(r+p)-t by ring]
      exact away (r+p) (by simp) (by omega)
  refine ⟨?_,strict⟩
  have h := sq_lt_sq.mp (fit.trans_lt strict)
  by_contra! no
  rw [abs_of_nonpos (sub_nonpos.mpr no)] at h
  have pos := mul_pos hq (show (0:ℤ) < p by omega)
  linarith only [h,pos]

/--
id: F4513
from: [I0659, F4507, F4511]
keywords: [conditional projection, no square root, integer lift, range elimination]

A transformed inner product and two squared-energy certificates
give an exact integer read from a field residue.
-/
theorem recover {I : Type*} {p : ℕ} (s : Finset I) (x y : I → ℤ)
    (z r q t U V : ℤ) (hq : 0 < q) (eq : (z : ZMod p) = (r : ZMod p))
    (rep : q*z-t = ∑ i ∈ s, x i*y i)
    (left : ∑ i ∈ s, x i^2 ≤ U) (right : ∑ i ∈ s, y i^2 ≤ V)
    (inside : |q*r-t| < q*p) (space : U*V < (q*p-|q*r-t|)^2) : z = r :=
  lift z r q t _ hq eq (project s x y z q t U V rep left right) inside space

end Akita.CenteredLift
