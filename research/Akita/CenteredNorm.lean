import Akita.GuardedUpdate
import Akita.CenteredLanes

/-! I0517. Keep all positions, permute the lanes, and authenticate the physical read. -/
namespace Akita.CenteredNorm
open Finset
noncomputable section
variable {R I J T : Type} [CommRing R]

def shift (s t : I → Bool) : I → Bool := fun i => if s i then !(t i) else t i

/--
id: F3476
from: [I0517, E03639, E03640]
keywords: [time lane, stage permutation, XOR, involution]

One shift handles both chronological and physical time including padding.
-/
theorem involution (s : I → Bool) : Function.Involutive (shift s) := by
  intro t
  funext i
  unfold shift
  cases s i <;> simp

/--
id: F3477
from: [I0517, F3476, F1588, E03639]
keywords: [time lane, projected read, transposed weight, XOR]

Transpose the physical permutation onto any chronological weights.
-/
theorem permute [Fintype I] [DecidableEq I] (s : I → Bool) (w x : (I → Bool) → R) :
    (∑ t, w (shift s t) * x (shift s t)) = ∑ t, w t * x t := by
  let e : (I → Bool) ≃ (I → Bool) := ⟨shift s, shift s, involution s, involution s⟩
  exact Equiv.sum_comp e (fun t => w t * x t)

/--
id: F3478
from: [I0517, F1588, F3474, E03641]
keywords: [linear rebasing, channel scatter, high words, time contraction]

Rebase all physical high reads once. Extra claims on the high part can
be folded in after the time point, independently of the low weights.
-/
theorem scatter [Fintype I] [Fintype J] [Fintype T] (D : I → J → R) (lo : I → T → R)
    (hi : J → T → R) (w : T → R) (a : I → R) (b : J → R) (B : R) :
    (∑ i, a i * ∑ t, w t * (lo i t + B * ∑ j, D i j * hi j t)) +
       (∑ j, b j * ∑ t, w t * hi j t) =
    (∑ i, a i * ∑ t, w t * lo i t) +
       ∑ j, (b j + B * ∑ i, a i * D i j) * ∑ t, w t * hi j t := by
  have h (i : I) :
      (∑ t, w t * (lo i t + B * ∑ j, D i j * hi j t)) =
      (∑ t, w t * lo i t) + ∑ j, B * D i j * ∑ t, w t * hi j t := by
    simp only [mul_add, sum_add_distrib, mul_sum]
    congr 1
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun t _ => by ring
  have g (y : J → R) :
      (∑ i, a i * ∑ j, B * D i j * y j) = ∑ j, (B * ∑ i, a i * D i j) * y j := by
    simp only [mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  simp_rw [h]
  simp only [mul_add, add_mul, sum_add_distrib]
  rw [g (fun j => ∑ t, w t * hi j t),add_assoc,add_comm (∑ j, B * _ * _) _]

/--
id: F3479
from: [I0517, F3410, E03641]
keywords: [old Q10 normalization, floor root, numerator cap, signed gain]

Use the integer square root of the certified row energy before bounding
the old numerator. The old quotient needs no 64-unit approximation premise.
-/
theorem oldCap (x g s h a : ℤ) (hs : s ≤ 2^56) (hx : x^2 ≤ s)
    (hg : |g| ≤ 196608) (hh : 0 ≤ h) (hl : h^2 ≤ 4*s+4295)
    (hu : 4*s+4295 < (h+1)^2) (ha : a = (2^31+h)/(2*h)) :
    |x*a*g| ≤ 2^48 := by
  have hp : 0 < h := by
    by_contra! bad
    have : h = 0 := by omega
    nlinarith [sq_nonneg x]
  have hr : h ≤ 2^30 := by nlinarith
  have ht : 2*|x| ≤ h := by
    by_contra! bad
    have b : h+1 ≤ 2*|x| := by omega
    have k := pow_le_pow_left₀ (by omega : 0 ≤ h+1) b 2
    rw [mul_pow, sq_abs] at k
    linarith
  have ha0 : 0 ≤ a := by rw [ha]; exact Int.ediv_nonneg (by omega) (by omega)
  have ha1 : a*(2*h) ≤ 2^31+h := by
    rw [ha]
    exact Int.ediv_mul_le _ (by omega)
  have hax : |x| * a ≤ 2^30 := by nlinarith [mul_le_mul_of_nonneg_right ht ha0]
  rw [abs_mul,abs_mul,abs_of_nonneg ha0]
  exact (mul_le_mul hax hg (abs_nonneg _) (by norm_num)).trans (by norm_num)

/--
id: F3480
from: [I0517, F3197, F3479, E03641]
keywords: [24-bit remainder, two labels, Q10, signed lift, integer division]

With a loose response for Y, two 16-bit labels suffice for the old
normalization. Only the first label needs an auxiliary source.
-/
theorem oldLift (m y a v : ℤ) (hm : |m| ≤ 2^48) (hy : |y| < 2^27)
    (ha : 0 ≤ a+32768 ∧ a+32768 < 65536) (hv : 0 ≤ v ∧ v < 65536)
    (eqn : ((256*(m-2^24*y-256*a) : ℤ) : ZMod RoundTie.P) = (v : ZMod RoundTie.P)) :
    y = (m+2^23)/2^24 := by
  rw [abs_le] at hm
  rw [abs_lt] at hy
  have z := WeakDivision.integer (P := RoundTie.P) 1 (256*(m-2^24*y-256*a)) v
    (2^60) 65535 (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by norm_num [RoundTie.P]) (by simpa using eqn)
  omega

end
end Akita.CenteredNorm
