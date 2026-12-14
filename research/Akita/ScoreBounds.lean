import Akita.ScoreBridge
import Akita.NormRows
import Akita.HeadCover

/-! I0184. All inequalities use integers. The ideal rotated vectors
are scaled by 2^28, including the Q4 rotation denominator. -/
namespace Akita.ScoreBounds
open Finset HeadCover

/--
id: F1103
from: [I0184, F0841, F0848]
keywords: [QK normalization, integer scale, root]

The root limits and the rounded reciprocal restrict all scales to the checked integer interval.
-/
theorem scaleBand (S h s : ℤ) (size : 0 ≤ S ∧ S ≤ 2^53)
    (root : 0 < h ∧ h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2)
    (heq : s = (2^31+h)/(2*h)) :
    65 ≤ h ∧ h ≤ 2^29 ∧ 2 ≤ s ∧ s ≤ 16519105 ∧ (2*s-1)*h ≤ 2^31 := by
  have low : 65 ≤ h := by
    by_contra! bad
    have := pow_le_pow_left₀ (show 0 ≤ h+1 by omega) (show h+1 ≤ 65 by omega) 2
    linarith [root.2.2]
  have high := (NormRows.complete S h size root.1.le root.2).1
  have pos : 0 < 2*h := by omega
  have left := (Int.le_ediv_iff_mul_le pos).mp heq.le
  have right := (Int.ediv_lt_iff_lt_mul pos).mp (show (2^31+h)/(2*h) < s+1 by omega)
  refine ⟨low,high,?_,?_,by linarith⟩
  · by_contra! bad
    have : s+1 ≤ 2 := by omega
    nlinarith
  · by_contra! bad
    have : 16519106 ≤ s := by omega
    nlinarith

/--
id: F1104
from: [I0184, F1103]
keywords: [RMSNorm, signed bound, reciprocal error]

All scales of at least 17 give normalized squared energy below the uniform certificate budget before applying gains.
-/
theorem tailEnergy (S h s : ℤ) (hpos : 0 < h)
    (root : 32*S+4295 < (h+1)^2) (scale : (2*s-1)*h ≤ 2^31) (large : 17 ≤ s) :
    S*s^2 ≤ 136*(2^24)^2 := by
  have a : 4294*32*S ≤ 4295*h^2 := by nlinarith [sq_nonneg (h-4294)]
  have b : 33*(s*h) ≤ 17*2^31 := by nlinarith
  have c := pow_le_pow_left₀ (show 0 ≤ 33*(s*h) by positivity) b 2
  nlinarith only [mul_le_mul_of_nonneg_right a (sq_nonneg s),c]

/--
id: F1105
from: [I0184, F1103]
keywords: [Q10, integer reciprocal, small scale]

At any fixed scale the root interval yields an integer cap for the exact scaled energy.
-/
theorem scaleEnergy (S h s H : ℤ) (bound : S ≤ 2^53)
    (hpos : 0 < h) (root : 32*S+4295 < (h+1)^2)
    (scale : (2*s-1)*h ≤ 2^31) (hs : 2 ≤ s)
    (pick : H = min (2^29) ((2^31)/(2*s-1))) (maxh : h ≤ 2^29) :
    S*s^2 ≤ min (2^53) ((H*H+2*H-4294)/32)*s^2 := by
  have le : h ≤ H := by
    rw [pick]
    exact le_min maxh ((Int.le_ediv_iff_mul_le (by omega : 0 < 2*s-1)).mpr (by linarith))
  refine mul_le_mul_of_nonneg_right (le_min bound ?_) (sq_nonneg _)
  apply (Int.le_ediv_iff_mul_le (by decide : (0:ℤ) < 32)).mpr
  nlinarith

variable {I : Type*} [Fintype I]

/--
id: F1106
from: [I0184]
keywords: [coordinate cap, weighted Cauchy, linear programming]

A threshold and a uniform per-cell cap upper bound the weighted energy at fixed total mass.
-/
theorem weighted (e lam : I → ℤ) (t cap total : ℤ) (ht : 0 ≤ t)
    (per : ∀ i, 0 ≤ e i ∧ e i ≤ cap) (mass : ∑ i, e i ≤ total) :
    ∑ i, lam i * e i ≤ t * total + cap * ∑ i, max 0 (lam i - t) := by
  calc
    _ ≤ ∑ i, (t * e i + cap * max 0 (lam i - t)) := by
      refine sum_le_sum fun i _ => ?_
      have a := mul_le_mul_of_nonneg_right (le_max_right 0 (lam i-t)) (per i).1
      have b := mul_le_mul_of_nonneg_left (per i).2 (le_max_left 0 (lam i-t))
      linarith
    _ ≤ _ := by
      rw [sum_add_distrib, ← mul_sum, ← mul_sum]
      exact add_le_add (mul_le_mul_of_nonneg_left mass ht) le_rfl

/--
id: F1107
from: [I0184]
keywords: [positive semidefinite, principal minors]

Both diagonal signs and the determinant certify nonnegativity of a binary quadratic form even at a zero pivot.
-/
theorem minor (p q r z w : ℤ) (hp : 0 ≤ p) (hq : 0 ≤ q) (det : r^2 ≤ p*q) :
    0 ≤ p*z^2 - 2*r*z*w + q*w^2 := by
  by_cases zero : p = 0
  · have : r = 0 := by subst p; nlinarith
    rw [zero,this]
    simp only [zero_mul, mul_zero, sub_zero, zero_add]
    exact mul_nonneg hq (sq_nonneg w)
  have positive : 0 < p := by omega
  apply nonneg_of_mul_nonneg_right _ positive
  nlinarith only [sq_nonneg (p*z-r*w), mul_le_mul_of_nonneg_right det (sq_nonneg w)]

/--
id: F1108
from: [I0184, F1107]
keywords: [Schur complement, rotary pair, diagonal weights]

Positive query weights and the checked two-by-two complement bound both signs of the bilinear score by four coordinate energies.
-/
theorem schur (a b c d u v k l x y z w : ℤ)
    (hu : 0 < u) (hv : 0 < v)
    (hp : 0 ≤ u*v*k - v*a*a - u*c*c)
    (hq : 0 ≤ u*v*l - v*b*b - u*d*d)
    (det : (v*a*b + u*c*d)^2 ≤ (u*v*k - v*a*a - u*c*c)*(u*v*l - v*b*b - u*d*d)) :
    2*|x*(a*z+b*w)+y*(c*z+d*w)| ≤ u*x^2 + v*y^2 + k*z^2 + l*w^2 := by
  have m := minor _ _ _ z w hp hq det
  have one (X Y : ℤ) :
      2*(X*(a*z+b*w)+Y*(c*z+d*w)) ≤ u*X^2 + v*Y^2 + k*z^2 + l*w^2 := by
    apply le_of_mul_le_mul_left _ (mul_pos hu hv)
    nlinarith only [m, mul_nonneg hv.le (sq_nonneg (u*X-a*z-b*w)),
      mul_nonneg hu.le (sq_nonneg (v*Y-c*z-d*w))]
  have e (n : ℤ) : 2*|n| = |2*n| := by rw [abs_mul,abs_of_nonneg (by decide : (0:ℤ) ≤ 2)]
  rw [e, abs_le]
  constructor
  · linarith only [one (-x) (-y)]
  · exact one x y

/--
id: F1109
from: [I0184, F1108]
keywords: [spectral norm, integral certificate, rotation]

A common positive integer singular-value bound on a pair is the equal-weight specialization of the diagonal certificate.
-/
theorem singular (a b c d t x y z w : ℤ) (ht : 0 < t)
    (hp : a*a+c*c ≤ t^2) (hq : b*b+d*d ≤ t^2)
    (det : (a*b+c*d)^2 ≤ (t^2-a*a-c*c)*(t^2-b*b-d*d)) :
    2*|x*(a*z+b*w)+y*(c*z+d*w)| ≤ t*x^2 + t*y^2 + t*z^2 + t*w^2 := by
  apply schur _ _ _ _ _ _ _ _ _ _ _ _ ht ht
  · nlinarith only [mul_le_mul_of_nonneg_left hp ht.le]
  · nlinarith only [mul_le_mul_of_nonneg_left hq ht.le]
  · nlinarith only [mul_le_mul_of_nonneg_left det (sq_nonneg t)]

/--
id: F1110
from: [I0184]
keywords: [Q4, integer rotation, squared norm]

The sum of squared coordinates grows by at most 289 before dividing by 16 when the squared phase length meets that bound.
-/
theorem rotationEnergy (a b c s : ℤ) (size : c^2+s^2 ≤ 289) :
    (c*a-s*b)^2 + (s*a+c*b)^2 ≤ 289 * (a^2+b^2) := by
  nlinarith only [mul_le_mul_of_nonneg_right size (add_nonneg (sq_nonneg a) (sq_nonneg b))]

def A : ℤ := 2^28

/--
id: F1111
from: [I0184, F0333, F0334]
keywords: [RoPE, double rounding, signed error]

The two rounds introduce at most one and a half output units per rotated coordinate under the displayed local error bounds.
-/
theorem roundingError (x y u v c s z : ℤ)
    (hx : |x - 2^24*u| ≤ 2^23) (hy : |y - 2^24*v| ≤ 2^23)
    (hc : |c| ≤ 16) (hs : |s| ≤ 16) (hz : |c*u+s*v-16*z| ≤ 8) :
    |c*x+s*y-A*z| ≤ 3*2^27 := by
  have a := mul_le_mul hc hx (abs_nonneg _) (by decide)
  have b := mul_le_mul hs hy (abs_nonneg _) (by decide)
  rw [← abs_mul, abs_le] at a b
  rw [abs_le] at hz ⊢
  unfold A
  constructor <;> linarith only [a,b,hz]

/--
id: F1112
from: [I0184, F1110]
keywords: [RMSNorm gain, rotary norm, scaling]

An unscaled energy budget of 200 and a phase-length bound of 17 imply a rotated norm budget of sixteen times the maximum gain.
-/
theorem energyCap (e g : ℤ) (size : e ≤ 200*(2^24)^2) :
    289*g^2*e ≤ (16*g*A)^2 := by
  unfold A
  nlinarith only [mul_le_mul_of_nonneg_left size (sq_nonneg g),sq_nonneg g]

/--
id: F1113
from: [I0184, F1111]
keywords: [rounding, dimension 128, Euclidean norm]

The aggregate error of one rotated vector is at most 17 units in Euclidean norm.
-/
theorem errorCap (x : Fin 128 → ℤ) (err : ∀ i, |x i| ≤ 3*2^27) :
    HeadCover.sq x ≤ (17*A)^2 := by
  calc
    HeadCover.sq x ≤ ∑ _ : Fin 128, (3*2^27:ℤ)^2 := by
      refine sum_le_sum fun i _ => ?_
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (err i) 2
    _ ≤ _ := by norm_num [A]

/--
id: F1114
from: [I0184, F0544]
keywords: [Cauchy–Schwarz, signed inner product, energy]

Two nonnegative norm budgets control the absolute value of an integer dot product.
-/
theorem cauchy (w v : I → ℤ) (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hw : HeadCover.sq w ≤ a^2) (hv : HeadCover.sq v ≤ b^2) : |dot w v| ≤ a*b := by
  have h := (sum_mul_sq_le_sq_mul_sq univ w v).trans
    (mul_le_mul hw hv (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))
  rw [abs_le]
  unfold dot
  constructor <;> nlinarith [mul_nonneg ha hb]

/--
id: F1115
from: [I0184, F1112, F1113, F1114]
keywords: [Q4, RoPE, roundoff, QK score]

Expanding the two integer vector errors bounds their contribution to a score, including the cross term.
-/
theorem score (Q K q k : I → ℤ) (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hq : HeadCover.sq q ≤ (16*a*A)^2) (hk : HeadCover.sq k ≤ (16*b*A)^2)
    (eq : HeadCover.sq (fun i => A*Q i-q i) ≤ (17*A)^2)
    (ek : HeadCover.sq (fun i => A*K i-k i) ≤ (17*A)^2) :
    |A^2 * dot Q K - dot q k| ≤ A^2 * 17 * (16*(a+b)+17) := by
  have hA : 0 < A := by decide
  have one := cauchy _ _ (16*a*A) (17*A) (by positivity) (by positivity) hq ek
  have two := cauchy _ _ (17*A) (16*b*A) (by positivity) (by positivity) eq hk
  have three := cauchy _ _ (17*A) (17*A) (by positivity) (by positivity) eq ek
  have decomp : A^2 * dot Q K - dot q k =
      dot q (fun i => A*K i-k i) + dot (fun i => A*Q i-q i) k +
      dot (fun i => A*Q i-q i) (fun i => A*K i-k i) := by
    unfold dot
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [decomp]
  exact (abs_add_le _ _).trans ((add_le_add ((abs_add_le _ _).trans
    (add_le_add one two)) three).trans (le_of_eq (by ring)))

/--
id: F1116
from: [I0184, F1115]
keywords: [causal gap, signed scores, denominator]

Absolute bounds on two ideal scores and the two errors give a common directed gap bound.
-/
theorem gap (s t q k total e : ℤ)
    (u : |A^2*s-q| ≤ A^2*e) (v : |A^2*t-k| ≤ A^2*e)
    (hq : 2*|q| ≤ total) (hk : 2*|k| ≤ total) :
    A^2 * (s-t) ≤ total + A^2*(2*e) := by
  rw [abs_le] at u v
  linarith only [u,v,mul_le_mul_of_nonneg_left (le_abs_self q) (by decide : (0:ℤ) ≤ 2),
    mul_le_mul_of_nonneg_left (neg_le_abs k) (by decide : (0:ℤ) ≤ 2),hq,hk]

/--
id: F1117
from: [I0184, F1108, F1109]
keywords: [QK gain, block decomposition, sum of squares]

Summing local absolute bounds over rotary pairs costs only the two aggregate weighted energies.
-/
theorem aggregate (z q k : I → ℤ) (a b : ℤ) (hq : ∑ i, q i ≤ a)
    (hk : ∑ i, k i ≤ b) (ok : ∀ i, 2 * |z i| ≤ q i + k i) :
    2 * |∑ i, z i| ≤ a+b := by
  have h := sum_le_sum (s := (univ : Finset I)) (fun i _ => ok i)
  rw [← mul_sum,sum_add_distrib] at h
  exact (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs z univ)
    (by decide : (0:ℤ) ≤ 2)).trans (h.trans (add_le_add hq hk))

/--
id: F1118
from: [I0184]
keywords: [relative position, RoPE, bilinear form]

The unrounded rotated score is a bilinear form in the original coordinates with simultaneous same-channel and cross-channel coefficients.
-/
theorem pairIdentity (a b c d x y z w C S D T : ℤ) :
    (C*(a*x)-S*(b*y))*(D*(c*z)-T*(d*w)) +
      (S*(a*x)+C*(b*y))*(T*(c*z)+D*(d*w)) =
    x*(a*c*(C*D+S*T)*z - a*d*(C*T-S*D)*w) +
      y*(b*c*(C*T-S*D)*z+b*d*(C*D+S*T)*w) := by ring

def normalized (x g h : ℤ) := (x*g*((2^31+h)/(2*h)) + 2^23) / 2^24
def axis (u C S : ℤ) := ((C*u+8)/16,(S*u+8)/16)
def inner (x y : ℤ × ℤ) := x.1*y.1+x.2*y.2
def localGap (m h a b c s d t : ℤ) :=
  let q := axis (normalized m a h) c s
  inner q (axis (normalized m b h) (-t) d) -
  inner q (axis (normalized (-m) b h) (-t) d)

/--
id: F1119
from: [I0184, F1118]
keywords: [32-bit overflow, counterexample, Qwen3-0.6B, signed inputs]

With the displayed gains and phases, raw axis amplitudes 16 and 64 yield exact rounded gaps exceeding one unsigned 32-bit word.
-/
theorem examples :
    (111:ℤ)^2 ≤ 32*16^2+4295 ∧ 32*16^2+4295 < (112:ℤ)^2 ∧
    (367:ℤ)^2 ≤ 32*64^2+4295 ∧ 32*64^2+4295 < (368:ℤ)^2 ∧
    localGap 16 111 1072 26880 4 16 16 0 = 4904429772 ∧
    localGap 16 111 1072 26880 (-14) (-9) (-9) 14 = 5306914072 ∧
    localGap 64 367 5152 3200 (-9) 14 14 9 = 4444079732 ∧
    (2:ℤ)^32 < 4444079732 := by decide

end Akita.ScoreBounds
