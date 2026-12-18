import Akita.CutDistance

/-! I0681. A large edge identifies the integer slope despite a
free bias. Use that edge to calibrate the other coordinates. -/
namespace Akita.AnchoredSlope
open CutDistance

def residual (d g x u : ℤ) := g*x-d*u

/--
id: F4718
from: [I0681, F4596, F4716, E04805]
keywords: [integer spacing, identifiability, residual equality]

An integer cannot be nonzero inside this strict bound.
-/
theorem vanish (M a : ℤ) (hm : 0 < M) (h : M*|a| < M) : a = 0 := by
  by_contra no
  have one : 1 ≤ |a| := by have := abs_pos.mpr no; omega
  exact h.not_ge (by simpa only [mul_one] using mul_le_mul_of_nonneg_left one hm.le)

/--
id: F4719
from: [I0681, F4599, F4715, F4716, F4718, E04805]
keywords: [common residual, slope identification, bias localization, anchor edge]

Two consecutive cuts pin the normalized slope. The absolute
intercept need only be localized to an open interval.
-/
theorem anchors (M d g x y u v s t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (left : x < t*d) (right : (t+1)*d ≤ y) (fine : 2*((y-x)*(v-u)) ≤ M)
    (ok : matchesOn M d g x y u v s) :
    0 < v-u ∧ residual d g x u = residual d g y v ∧
      |M*residual d g x u-d*s| < d*(v-u) := by
  obtain ⟨pv,bound⟩ := slope _ _ _ _ _ _ _ _ t (t+1) hm hd hg (by omega) left right ok
  rw [show t+1-t=1 by omega,mul_one] at bound
  have sl := vanish M _ hm (bound.trans_le fine)
  have cp := (atCut _ _ _ _ _ _ _ _ t hm hd hg left (by linarith) ok).2
  have eq : d*err M d g x y u v s t = (y-x)*(M*residual d g x u-d*s) := by
    unfold err residual
    linear_combination M*(t*d-x)*sl
  have h := mul_lt_mul_of_pos_left cp (abs_pos.mpr hd.ne')
  rw [← abs_mul,eq,abs_mul,abs_of_pos (by linarith : 0 < y-x),
    abs_of_pos hd,mul_left_comm d] at h
  exact ⟨pv,by unfold residual; linarith only [sl],
    (mul_lt_mul_iff_right₀ (by linarith : 0 < y-x)).mp h⟩

/--
id: F4720
from: [I0681, F4715, F4718, F4719, E04805]
keywords: [anchored interval, signed denominator, integer propagation, slope separation]

A known endpoint residual within dV and a crossing determinant
within DW identify the slope on the second edge. The anchor
can lie on either side of the crossing but cannot be on it.
-/
theorem extend (M d D V W A B E L : ℤ) (hm : 0 < M) (hd : 0 < d)
    (p : 0 < D) (ha : A ≠ 0) (anchor : |B| < d*V) (test : |E| < D*W)
    (eq : d*E-D*B = M*(A*L)) (fine : d*D*(V+W) ≤ M) : L = 0 := by
  have h := (abs_sub (d*E) (D*B)).trans_lt
    (show |d*E|+|D*B| < d*(D*W)+D*(d*V) by
      rw [abs_mul,abs_mul,abs_of_pos hd,abs_of_pos p]
      exact add_lt_add (mul_lt_mul_of_pos_left test hd) (mul_lt_mul_of_pos_left anchor p))
  rw [eq,abs_mul,abs_of_pos hm] at h
  exact (mul_eq_zero.mp (vanish M (A*L) hm (by linarith only [h,fine]))).resolve_left ha

/--
id: F4721
from: [I0681, F4600, F4715, F4719, F4720, E04805]
keywords: [translated rigidity, arbitrary intercept, common residue, anchor segments]

An edge crossing two thresholds and one additional crossing
per coordinate determine a common residual for the whole column.
The side lengths are bounded separately from the thresholds.
-/
theorem column {I : Type*} (r w : I → ℤ) (a b : I) (M d g s t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (left : r a < t*d) (right : (t+1)*d ≤ r b)
    (fine : 2*((r b-r a)*(w b-w a)) ≤ M)
    (dense : ∀ i j, i=a ∨ j=b → d*(r j-r i)*(w b-w a+(w j-w i)) ≤ M)
    (ok : ∀ i j, i=a ∨ j=b → matchesOn M d g (r i) (r j) (w i) (w j) s) :
    ∀ i, residual d g (r i) (w i) = residual d g (r a) (w a) := by
  obtain ⟨_,eq,bound⟩ := anchors _ _ _ _ _ _ _ _ t hm hd hg left right fine
    (ok a b (.inl rfl))
  intro i
  by_cases side : r i < t*d
  · have q := (atCut _ _ _ _ _ _ _ _ t hm hd hg side (by linarith : t*d ≤ r b)
      (ok i b (.inr rfl))).2
    rw [eq] at bound ⊢
    apply (sub_eq_zero.mp _).symm
    apply extend M d (r b-r i) (w b-w a) (w b-w i) (t*d-r b) _ _ _ hm hd
      (by linarith) (by linarith) bound q _ (dense i b (.inr rfl))
    unfold residual err
    ring
  · have q := (atCut _ _ _ _ _ _ _ _ t hm hd hg left (not_lt.mp side)
      (ok a i (.inl rfl))).2
    apply sub_eq_zero.mp
    apply extend M d (r i-r a) (w b-w a) (w i-w a) (t*d-r a) _ _ _ hm hd
      (by omega) (by omega) bound q _ (dense a i (.inl rfl))
    unfold residual err
    ring

end Akita.AnchoredSlope
