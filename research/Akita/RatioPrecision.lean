import Akita.RatioTransport

/-! I0686. Existence holds even for coarse choices. A single precision
budget suffices for the sharp comparison with ordinary grid rounding. -/
namespace Akita.RatioPrecision
open Finset RatioDirection RatioGrid RatioTransport RatioScale
variable {I : Type} [Fintype I] {m : I → ℤ} {P Q : ℤ}

/--
id: F4790
from: [I0686, F4758, F4784, F4788, E04849, E04854]
keywords: [canonical response, rescaling, integer denominator, product alphabet]

Any certified direction on copies is exactly the replication of
a certified direction on the original product grid.
-/
theorem descend (e : Cover m P Q) (x : I → ℤ) (v : Slot e → ℤ)
    (p q : ℤ) (hq : 0 < Q) (c : cert (src e x) v e.R p q) :
    ∃ h, rep e h=v ∧ admissible m x h P Q p (e.C*q) := by
  let h := gridCode m x p (e.C*q)
  have cp := mul_pos e.posC c.1
  have same : code (src e x) (e.C*p) (e.C*q) = v :=
    (invariant _ _ _ _ _ cp c.1 (by ring)).trans c.2.2.2
  have eq : rep e h=v := (RatioGrid.nearest _ _ _ _ c.1).symm.trans same
  refine ⟨h,eq,(equivalent e x h p _ hq).mpr ?_⟩
  rw [eq]
  refine ⟨cp,mul_pos e.posC c.2.1,?_,same⟩
  linear_combination e.C*c.2.2.1

/--
id: F4791
from: [I0684, I0686, F4759, F4763, F4782, F4785, F4787, F4788, F4790, E04849]
keywords: [nonzero input, rational squared radius, unique code, arbitrary steps]

Every nonzero input has exactly one canonical answer on every
positive product grid at any positive rational target.
-/
theorem canonical (x : I → ℤ) (hm : ∀ i, 0 < m i)
    (hp : 0 < P) (hq : 0 < Q) (nz : ∃ i, x i ≠ 0) :
    ∃! h, ∃ p q, admissible m x h P Q p q := by
  obtain ⟨e,_,_,_⟩ := cover hm P (P*Q) 0 hp (mul_pos hp hq) (P:=P) (Q:=Q) (by ring)
  have live : ∃ j, src e x j ≠ 0 := by
    obtain ⟨i,xi⟩ := nz
    have ni : 0 < e.n i := Int.natCast_pos.mp (by
      rw [e.counts]
      exact mul_pos e.posD (by have := hm i; positivity))
    have ci : e.c i ≠ 0 := left_ne_zero_of_mul (by rw [e.step]; exact e.posC.ne')
    exact ⟨.inl ⟨i,⟨0,ni⟩⟩,mul_ne_zero ci xi⟩
  obtain ⟨v,p,q,c⟩ := RatioBox.existsCert _ _ e.posR live
  obtain ⟨h,_,ok⟩ := descend _ _ _ _ _ hq c
  refine ⟨h,⟨_,_,ok⟩,?_⟩
  rintro k ⟨s,t,kok⟩
  exact cancel e (RatioDirection.unique _ _ _ _ _ _ _ _ e.posR
    ((equivalent e _ _ _ _ hq).mp kok) ((equivalent e _ _ _ _ hq).mp ok)).2

/--
id: F4792
from: [I0685, I0686, F4778, F4783, F4787, F4788, F4789, E04854, E04855]
keywords: [relative error, channel precision, RMS target, arbitrary dimension, grid distortion]

A single budget on the sum of squared steps controls the relative
distortion at any width, compared with every code on the same grid.
-/
theorem relative (x h z : I → ℤ) (p q b : ℤ) (a : ℝ)
    (hm : ∀ i, 0 < m i) (hp : 0 < P) (hq : 0 < Q) (hb : 0 < b) (ha : 0 < a)
    (cost : Q*b^2*RatioDirection.norm m ≤ P)
    (rad : a^2*P=(Q:ℝ)*RatioDirection.norm x) (c : admissible m x h P Q p q) :
    (4*(b:ℝ)^2-2*b+1)*loss x (out m h) a ≤
      (4*(b:ℝ)^2+2*b+1)*loss x (out m z) a := by
  obtain ⟨e,base⟩ := padded hm b hp hq hb cost
  have co := (equivalent e x h p q hq).mp c
  have pp : (0:ℝ) < Q := by exact_mod_cast hq
  have cp : (0:ℝ) < e.C := by exact_mod_cast e.posC
  have dp : (0:ℝ) < e.D := by exact_mod_cast e.posD
  have rr : (Q:ℝ)*e.R^2=(e.D:ℝ)*P := by exact_mod_cast e.radius
  have r : ((e.C:ℝ)*a)^2*e.R^2=(RatioDirection.norm (src e x):ℝ) := by
    rw [(moments e x h).2.2]
    push_cast
    apply mul_left_cancel₀ pp.ne'
    linear_combination (e.C:ℝ)^2*a^2*rr + (e.D:ℝ)*e.C^2*rad
  have cmp := RatioComparison.relative _ _ (rep e z) _ _ _ _ _ e.posR hb
    (mul_pos cp ha) base r co
  rw [error _ _ _ _ ha,error _ _ _ _ ha] at cmp
  apply le_of_mul_le_mul_left _ dp
  linarith only [cmp]

end Akita.RatioPrecision
