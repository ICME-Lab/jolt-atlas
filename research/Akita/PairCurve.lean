import Akita.FoldCarry
import Akita.Checkpoint
import Akita.DeviceBins

/-! I0593. Eliminate the pair layer below the retained four-word
products. Restore its exact terminals for the following word layer. -/
namespace Akita.PairCurve
open Finset ProductLeaves Checkpoint
open TwoPoints (line)
noncomputable section
variable {I F : Type*} [Field F]

def P {A : Type*} [CommRing A] (a c : A × A) := c.1*c.2-a.1*a.2
def S (a c : F × F) := c.1+c.2-(a.1+a.2)
def curve (z : F) (a b c d : F × F) :=
  (prod z c-prod z a)*(prod z d-prod z b)

/--
id: F3966
from: [I0593, F1018, F3932]
keywords: [pole moments, GKR, paired checkpoint, quadratic curvature]

The highest pole bit can be contracted once over three scalar
statistics per eight-word group. The shifts may be equal. -/
theorem moments (x z t : F) (a b c d : F × F) :
    line x (curve z a b c d) (curve t a b c d) =
      P a c * P b d - line x z t * (P a c * S b d + S a c * P b d)
        + line x (z*z) (t*t) * (S a c * S b d) := by
  have e (u : F) (l r : F × F) : prod u r - prod u l = P l r - u * S l r := by
    rw [← Checkpoint.cancel]
    rfl
  unfold curve
  rw [e,e,e,e]
  unfold line
  ring

/--
id: F3967
from: [I0593, F3966]
keywords: [paired checkpoint, equality suffix, partial sum, leaf type]

The moments can be introduced after summing with the remaining
suffix. The identical suffix on both pole slices is essential. -/
theorem collect (s : Finset I) (w : I → F) (x z t : F) (a b c d : I → F × F) :
    (∑ i ∈ s, (w i*(1-x))*curve z (a i) (b i) (c i) (d i)) +
    (∑ i ∈ s, (w i*x)*curve t (a i) (b i) (c i) (d i)) =
    (∑ i ∈ s, w i * (P (a i) (c i) * P (b i) (d i))) -
      line x z t * ∑ i ∈ s, w i *
        (P (a i) (c i) * S (b i) (d i) + S (a i) (c i) * P (b i) (d i)) +
      line x (z*z) (t*t) * ∑ i ∈ s, w i * (S (a i) (c i) * S (b i) (d i)) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  have h := congrArg (fun v => w i * v) (moments x z t (a i) (b i) (c i) (d i))
  dsimp only [line] at h ⊢
  linear_combination h

/--
id: F3968
from: [I0593, F1019, F3964]
keywords: [lane fold, adjacent products, missing level, paired pole]

The two retained child lanes must be four source words apart
across the first fold. Restoring one pole never uses the other. -/
theorem rebuild (w : ℕ → F) (z r : F) (i j : ℕ) :
    let k := 8*i+2*j
    let a := (w k,w (k+1))
    let c := (w (k+4),w (k+5))
    pair z a + r*(P a c - z*S a c) =
      LowProjection.mix r (prod z a) (prod z c) := by
  exact Checkpoint.folded _ _ _ _

/--
id: F3969
from: [I0593, F3966, F0837, F0838]
keywords: [signed product, range check, unsigned magnitude, field modulus]

Use the component bounds of F0837 twice. Each of the two nonconstant
coefficients fits signed 64-bit arithmetic. The constant fits one
unsigned magnitude with an external sign. -/
theorem widths (a b u v : ℤ) (ha : |a| ≤ 4294836225) (hb : |b| ≤ 4294836225)
    (hu : |u| ≤ 131070) (hv : |v| ≤ 131070) :
    |a*b| < (RoundTie.P:ℤ) ∧ |a*v+u*b| < 2^50 ∧ |u*v| < 2^34 := by
  refine ⟨?_,?_,mixedBound u v hu hv⟩
  · rw [abs_mul]
    exact lt_of_le_of_lt (mul_le_mul ha hb (abs_nonneg _) (by decide)) (by decide)
  · have h := abs_add_le (a*v) (u*b)
    rw [abs_mul,abs_mul] at h
    exact lt_of_le_of_lt (h.trans (add_le_add
      (mul_le_mul ha hv (abs_nonneg _) (by decide))
      (mul_le_mul hu hb (abs_nonneg _) (by decide)))) (by decide)

/--
id: F3970
from: [I0593, F3969]
keywords: [signed overflow, 16-bit counterexample, field reduction]

The all-zero and all-maximal pairs realize the wide constant.
A direct signed 64-bit product is insufficient. -/
theorem wide :
    let lo : ℤ × ℤ := (0,0)
    let hi : ℤ × ℤ := (65535,65535)
    let c := P lo hi * P lo hi
    2^63 < c ∧ c < (RoundTie.P:ℤ) ∧ P hi lo * P lo hi = -c := by decide

/--
id: F3971
from: [I0593, F3969, F3970]
keywords: [unsigned multiplication, modular negation, canonical word, signed magnitude]

Determine the sign after computing an unsigned absolute product.
A zero factor must give zero even if the other factor is negative. -/
theorem signedWord (a b : ℤ) (bound : |a*b| < (RoundTie.P:ℤ)) :
    let m := |a| * |b|
    let y := if a*b < 0 then (RoundTie.P:ℤ)-m else m
    0 ≤ y ∧ y < (RoundTie.P:ℤ) ∧ (y : ZMod RoundTie.P) = ((a:ZMod RoundTie.P)*b) := by
  rw [← abs_mul]
  dsimp only
  split
  · next h =>
    rw [abs_of_neg h] at bound ⊢
    refine ⟨by omega,by omega,?_⟩
    rw [Int.cast_sub,Int.cast_natCast,ZMod.natCast_self,Int.cast_neg,Int.cast_mul]
    ring
  · next h =>
    rw [abs_of_nonneg (le_of_not_gt h)] at bound ⊢
    exact ⟨by omega,bound,Int.cast_mul a b⟩

/--
id: F3972
from: [I0593, F1022, F3964, F3968]
keywords: [row address, pole bit, high axis, eight-word group]

The two outputs of a fused worker share one pole. Stripping
the pole leaves the same aligned group in both slices. -/
theorem address (n i j : ℕ) (h : i < 2*n) (u : j < 2) :
    (2*i+j)/(2*n) = i/n ∧ (2*i+j)%(2*n) = 2*(i%n)+j ∧
      8*((2*i+j)%(2*n))+7 < 16*n := by
  have hn : 0 < n := by omega
  have a : 2*(i%n)+j < 2*n := by have := Nat.mod_lt i hn; omega
  have e : 2*i+j = 2*n*(i/n)+(2*(i%n)+j) := by
    rw [mul_assoc 2 n (i/n)]
    have e := Nat.div_add_mod i n
    omega
  rw [e,Nat.mul_add_div (by omega),Nat.div_eq_of_lt a,add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt a]
  exact ⟨rfl,rfl,by omega⟩

/--
id: F3973
from: [I0593, F1024, F3965]
keywords: [GKR, logical traffic, heap capacity, 16-bit words, parent omission]

Per eight words the old pair layer has eight fields across two
poles. It is written once and read by the ascent, difference and
first fold. Regeneration reads an extra eight words for curvature
and sixteen for the two folds. This is a logical traffic count. -/
theorem traffic :
    8*16*(2^27) = 2^34 ∧
    (8*16*4-24*2)*(2^30/8:ℕ) = 62277025792 := by decide

end
end Akita.PairCurve
