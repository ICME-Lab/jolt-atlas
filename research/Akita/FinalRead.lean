import Akita.VocabularyBlocks
import Akita.FactoredRows

/-! I0614. The coarse vocabulary row may be any short witness.
The public copy of the final direction is redundant if the last trace
and the following two moment checks are authenticated. -/
namespace Akita.FinalRead
open Finset HeadCover FoldedCover

/--
id: F4170
from: [I0614, F1354, E04367]
keywords: [signed trace, coarse row, integer lifting, norm, coordinate bound]

Lift the reported squared norm using only the width of the committed
words. The sharper pointwise bound is a conclusion.
-/
theorem short (c : Row) (n : ℤ) (box : ∀ j, |c j| ≤ 32768)
    (hn : 0 ≤ n ∧ n ≤ 1024^2)
    (eqn : (n : ZMod P) = (HeadCover.sq c : ZMod P)) :
    n = HeadCover.sq c ∧ ∀ j, |c j| ≤ 1024 := by
  have small : ∀ i, |c i| ≤ 2^23 := fun i => (box i).trans (by decide)
  have lifted : n = HeadCover.sq c := by
    rw [show HeadCover.sq c = dot c c by simp only [HeadCover.sq,dot,pow_two]] at eqn ⊢
    exact liftDot c c small small n (by rw [abs_le]; omega) eqn
  refine ⟨lifted, fun j => ?_⟩
  have h : c j ^ 2 ≤ HeadCover.sq c := by
    exact single_le_sum (f:=fun i => c i ^ 2) (fun i _ => sq_nonneg _) (mem_univ j)
  have u := h.trans (lifted.symm.le.trans hn.2)
  simpa only [abs_of_nonneg (by decide : (0:ℤ) ≤ 1024)] using (sq_le_sq.mp u)

/--
id: F4171
from: [I0614, F3301, F3802, F3803, F4170]
keywords: [arbitrary rounding, auxiliary input, signed query, outsider score, exact transfer]

A modular self-product followed by a modular residual measurement
suffices for the exact outsider test. Only the gain bound and original
last direction are needed on the exact side.
-/
theorem outsider (g h c w : Row) (s n d e r t : ℤ)
    (hg : ∀ i, |g i| ≤ 15680) (hh : HeadCover.sq h ≤ 32786^2)
    (box : ∀ j, |c j| ≤ 32768) (hs : 0 < s ∧ s ≤ 2^21)
    (hn : 0 ≤ n ∧ n ≤ 1024^2) (hd : 0 ≤ d ∧ d ≤ (s*e)^2)
    (he : 0 ≤ e ∧ e ≤ 16)
    (eqn : (n : ZMod P) = (HeadCover.sq c : ZMod P))
    (eqd : (d : ZMod P) = (HeadCover.sq (diff 1 s (fun i => g i*h i) c) : ZMod P))
    (hr : 0 ≤ r) (hw : HeadCover.sq w ≤ r^2)
    (ok : dot w c ≤ t/s - r*e) :
    dot w (fun i => g i*h i) ≤ t := by
  have b := (short c n box hn eqn).2
  have prod : s*e ≤ (2:ℤ)^21*16 := mul_le_mul hs.2 he.2 he.1 (by decide)
  have cap : d ≤ 2^60 :=
    hd.2.trans ((pow_le_pow_left₀ (mul_nonneg hs.1.le he.1) prod 2).trans (by decide))
  have actual := VocabularyBlocks.residual _ c s n d (VocabularyBlocks.gained g h hg hh)
    b hs hn ⟨hd.1,cap⟩ eqn eqd
  exact CoarseWinner.coarse w _ c s r e t hs.1 hr he.1 hw (actual.symm.le.trans hd.2) ok

section Products
variable {F T J A : Type*} [CommRing F] [Fintype T] [Fintype J] [Fintype A]

/--
id: F4172
from: [I0614, E04369]
keywords: [polarization, short left factor, square norm, common coefficient, gain]

The original direction product can carry the gain-square term.
The only additional left factor is the signed coarse word.
-/
theorem products (h c g s a b u : F) :
    h*(u + b*g^2*h) + c*((a+s^2*b)*c-2*s*b*g*h) =
    h*u+a*c^2+b*(g*h-s*c)^2 := by ring

/--
id: F4173
from: [I0614, F4172]
keywords: [moment terminal, transpose, short coordinate, rank one, gain square]

The three new second-operand summands separate in time and channel.
Here v and w are independent terminal tags for H and C.
-/
theorem terminal (p a b s : T → F) (q g : J → F)
    (h c : T → J → F) (v w : F) :
    (∑ t, ∑ j, p t*q j*(v*(b t*g j^2*h t j) +
      w*((a t+s t^2*b t)*c t j-2*s t*b t*g j*h t j))) =
    ∑ t, ∑ j, ((p t*v*b t)*(q j*g j^2)*h t j +
      (p t*w*(a t+s t^2*b t))*q j*c t j +
      (-(p t*w*2*s t*b t))*(q j*g j)*h t j) := by
  apply sum_congr rfl
  intro t _
  exact sum_congr rfl (fun j _ => by ring)

/--
id: F4174
from: [I0614, F3306, E04369]
keywords: [matrix column, time transpose, vocabulary tiles, final direction, common point]

When a tile has a separate time vector the mixed channel claims still
need only one trace read. The gained case uses q times the public gain.
-/
theorem mix (tags : A → F) (times : A → T → F) (q g : J → F)
    (h : T → J → F) :
    (∑ i, tags i * (∑ j, q j * (∑ t, times i t * (g j*h t j)))) =
    ∑ t, (∑ i, tags i * times i t) * (∑ j, (q j*g j)*h t j) := by
  calc
    _ = ∑ i, ∑ t, tags i * times i t * (∑ j, (q j*g j)*h t j) := by
      apply sum_congr rfl
      intro i _
      simp only [mul_sum]
      rw [sum_comm]
      apply sum_congr rfl
      intro t _
      exact sum_congr rfl (fun j _ => by ring)
    _ = _ := by rw [sum_comm]; simp only [sum_mul]
end Products

end Akita.FinalRead
