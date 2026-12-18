import Akita.NearComparison
import Akita.RatioAngle
import Mathlib.NumberTheory.DiophantineApproximation.Basic

/-! I0696. The multiplier depends on the allowed directions, not
on the denominator of the exact scale. -/
namespace Akita.NearRatio
open Finset RatioDirection
variable {I : Type} [Fintype I]

/--
id: F4898
from: [I0696, E04901, E04906]
keywords: [Dirichlet approximation, rational scale, bounded denominator, integer remainder]

Clear the denominators in the order-M approximation, preserving
the extra unit in the order needed for a strict inequality.
-/
theorem approximate (N D M : ℤ) (hd : 0 < D) (hm : 0 < M) :
    ∃ a b : ℤ, 0 < b ∧ b ≤ M ∧ (M+1)*|b*N-a*D| ≤ D := by
  obtain ⟨a,b,hb,lim,err⟩ := Real.exists_int_int_abs_mul_sub_le ((N:ℝ)/D)
    (n:=M.toNat) (by omega)
  refine ⟨a,b,hb,by omega,?_⟩
  have d : (0:ℝ) < D := by exact_mod_cast hd
  have m : (0:ℝ) < M := by exact_mod_cast hm
  have cast : (M.toNat:ℝ)=(M:ℝ) := by exact_mod_cast Int.toNat_of_nonneg hm.le
  rw [cast,← mul_div_assoc,div_sub' d.ne',mul_comm (D:ℝ) (a:ℝ),abs_div,abs_of_pos d] at err
  have bd := (div_le_div_iff₀ d (by positivity : (0:ℝ)<M+1)).mp err
  rw [one_mul,mul_comm] at bd
  exact_mod_cast bd

/--
id: F4899
from: [I0684, I0696, F4754, F4758, E04907]
keywords: [full numerator, exact direction, same ratio, canonical scale]

The original dot and norm give a positive unreduced fraction
with exactly the same tie decisions as any valid description.
-/
theorem full (x h : I → ℤ) (R p q : ℤ) (hr : 0 < R) (ok : cert x h R p q) :
    cert x h R (num x h) (den R h) := by
  have hd := positive R h hr
  have hn := pos_of_mul_pos_right (ok.2.2.1.symm ▸ mul_pos ok.1 hd) ok.2.1.le
  exact ⟨hn,hd,mul_comm _ _,(invariant x _ _ _ _ hn ok.1
    (by linarith only [ok.2.2.1])).trans ok.2.2.2⟩

/--
id: F4900
from: [I0553, I0684, I0696, F4756, F4760, F4765, E04907]
keywords: [minimum positive scale, maximum scale, integer input, bounded energy]

The integer scale numerator times the target radius reaches at
least the denominator. The upper side uses normalized energy.
-/
theorem endpoints (x h : I → ℤ) (R p q C : ℤ) (hr : 0 < R) (hc : 0 < C)
    (ok : cert x h R p q) (en : RatioDirection.norm x ≤ R^2*C^2) :
    q ≤ R*p ∧ p ≤ C*q := by
  have nz : ∃ i, x i ≠ 0 := by
    by_contra! all
    have z : num x h=0 := by simp [num,all]
    have ht := ok.2.2.1
    rw [z,mul_zero] at ht
    exact (mul_pos ok.1 (positive R h hr)).ne ht
  have hq := ok.2.1
  constructor
  · obtain ⟨i,ni⟩ := nz
    have hi := RatioBox.axis x R p q hr (fun z _ => upper _ _ _ _ _ ok z) i
    rw [abs_mul,abs_of_pos hq] at hi
    exact (le_mul_of_one_le_right hq.le (by have := abs_pos.mpr ni; omega)).trans hi
  · have e := RatioAngle.energy x h R p q ok
    have v : 0 ≤ RatioDirection.norm (RatioAngle.gap x h p q) := sum_nonneg fun _ _ => sq_nonneg _
    apply (sq_le_sq₀ ok.1.le (mul_pos hc hq).le).mp
    apply le_of_mul_le_mul_right _ (pow_pos hr 2)
    linarith only [e,v,mul_le_mul_of_nonneg_left en (sq_nonneg q)]

/--
id: F4901
from: [I0684, I0696, F4898, F4900, E04901, E04907]
keywords: [positive numerator, finite order, no endpoint exclusions, exact normalization]

The approximation is positive throughout the scale range.
Both numerator and denominator admit public integer bounds.
-/
theorem choose (N D R C : ℤ) (hr : 0 < R) (hc : 0 < C) (hd : 0 < D)
    (lo : D ≤ R*N) (hi : N ≤ C*D) :
    ∃ a b : ℤ, 0 < a ∧ a ≤ (2*R+1)*C ∧ 0 < b ∧ b ≤ 2*R+1 ∧
      (2*R+2)*|b*N-a*D| ≤ D := by
  obtain ⟨a,b,hb,lim,err⟩ := approximate N D (2*R+1) hd (by omega)
  rw [show 2*R+1+1=2*R+2 by ring] at err
  have nn := pos_of_mul_pos_right (hd.trans_le lo) hr.le
  have small : R*|b*N-a*D| < D := by
    rcases (abs_nonneg (b*N-a*D)).eq_or_lt with z|pos
    · rw [← z,mul_zero]
      exact hd
    exact lt_of_lt_of_le (mul_lt_mul_of_pos_right (by omega) pos) err
  have le : |b*N-a*D| < D :=
    lt_of_le_of_lt (le_mul_of_one_le_left (abs_nonneg _) (by omega)) small
  refine ⟨a,b,?_,?_,hb,lim,err⟩
  · by_contra! bad
    have t : N ≤ |b*N-a*D| := by
      linarith only [mul_nonpos_of_nonpos_of_nonneg bad hd.le,le_abs_self (b*N-a*D),
        le_mul_of_one_le_left nn.le (show 1 ≤ b by omega)]
    exact small.not_ge (lo.trans (mul_le_mul_of_nonneg_left t hr.le))
  · by_contra! bad
    have gt := mul_le_mul_of_nonneg_right (show (2*R+1)*C+1 ≤ a by omega) hd.le
    linarith only [gt,(abs_lt.mp le).1,mul_le_mul_of_nonneg_left hi hb.le,
      mul_le_mul_of_nonneg_right lim (mul_pos hc hd).le]

/--
id: F4902
from: [I0684, I0696, F4756, F4761, F4896, F4899, F4900, F4901, E04907]
keywords: [witness existence, all integer rows, signed residual, dense ties]

One fraction works simultaneously for every position of every
certified row under the stated energy ceiling.
-/
theorem represent (x h : I → ℤ) (R p q C : ℤ) (hr : 0 < R) (hc : 0 < C)
    (ok : cert x h R p q) (en : RatioDirection.norm x ≤ R^2*C^2) :
    ∃ a b E : ℤ, 0 < a ∧ a ≤ (2*R+1)*C ∧ 0 < b ∧ b ≤ 2*R+1 ∧
      E=b*num x h-a*den R h ∧ (2*R+2)*|E| ≤ den R h ∧
      ∀ i, NearComparison.core a E (h i) (b*x i-a*h i) := by
  have v := full _ _ _ _ _ hr ok
  have ed := endpoints _ _ _ _ _ _ hr hc v en
  obtain ⟨a,b,ha,lim,hb,top,err⟩ := choose _ _ _ _ hr hc v.2.1 ed.1 ed.2
  let E := b*num x h-a*den R h
  have fit : (2*R+1)*|E| < den R h := by
    rcases (abs_nonneg E).eq_or_lt with z|pos
    · rw [← z,mul_zero]
      exact v.2.1
    exact lt_of_lt_of_le (mul_lt_mul_of_pos_right (by omega) pos) err
  have cap : RatioBox.bounded h R := by
    rw [← ok.2.2.2]
    exact RatioBox.closed _ _ _ _ hr ok.1 (fun z _ => upper _ _ _ _ _ ok z)
  exact ⟨a,b,E,ha,lim,hb,top,rfl,err,fun i =>
    (NearComparison.exactCore _ _ _ _ _ _ _ _ v.1 ha hb rfl (cap i) fit).mp
      (congrFun v.2.2.2 i)⟩

end Akita.NearRatio
