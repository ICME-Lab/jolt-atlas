import Akita.SharedBins
import Akita.Poles

/-! I0152. Use the preceding GKR pair as the endpoints of the
next layer. Project both coordinates with the fresh mixing scalar. -/
namespace Akita.TreeEndpoints
open Finset LowProjection

variable {F I J : Type*} [Field F]

def quad (t a b k : F) := a + t * (b-a) + t * (t-1) * k
def factor (x t : F) := (1-x) + t * (x-(1-x))
def proj (r : F) (a : F × F) := a.1 + r * a.2
def join (a b : F × F) : F × F :=
  (a.1*b.2 + a.2*b.1, a.2*b.2)
def line (t : F) (a b : F × F) : F × F :=
  (mix t a.1 b.1, mix t a.2 b.2)
def endpoint (s : Finset I) (w : I → F) (a b : I → F × F) : F × F :=
  (∑ i ∈ s, w i * (join (a i) (b i)).1, ∑ i ∈ s, w i * (join (a i) (b i)).2)

/--
id: F0718
from: [I0152, F0661]
keywords: [LogUp-GKR, parent endpoint, numerator, denominator, linear projection]

Both sums from the parent layer can be projected using any later mixing coefficient.
-/
theorem parent (r : F) (s : Finset I) (w : I → F) (a b : I → F × F) :
    proj r (endpoint s w a b) = ∑ i ∈ s, w i * proj r (join (a i) (b i)) := by
  unfold proj endpoint
  simp only [mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0719
from: [I0152, F0410]
keywords: [LogUp-GKR, bilinear interpolation, projected fraction, leading coefficient]

Projecting a merged pair of affine lines gives a quadratic whose leading coefficient merges the differences.
-/
theorem bilinear (t r : F) (a b c d : F × F) :
    proj r (join (line t a c) (line t b d)) =
    quad t (proj r (join a b)) (proj r (join c d)) (proj r (join (c-a) (d-b))) := by
  simp only [proj, join, line, Prod.fst_sub, Prod.snd_sub, quad]
  rw [samples, samples, samples]
  ring

/--
id: F0720
from: [I0152]
keywords: [sumcheck, quadratic interpolation, suffix weights]

The three coefficients of the endpoint representation can be accumulated with arbitrary common weights.
-/
theorem accumulate (s : Finset I) (w a b k : I → F) (t : F) :
    ∑ i ∈ s, w i * quad t (a i) (b i) (k i) =
    quad t (∑ i ∈ s, w i * a i) (∑ i ∈ s, w i * b i) (∑ i ∈ s, w i * k i) := by
  unfold quad
  rw [← sum_sub_distrib, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0721
from: [I0152, F0718, F0719, F0720]
keywords: [GKR, fraction tree, endpoint reuse, suffix point]

If the two preceding fraction pairs have the prescribed common suffix, their projections leave only the difference term to be summed.
-/
theorem fractions (s : Finset I) (w : I → F) (a b c d : I → F × F)
    (p q : F × F) (ha : p = endpoint s w a b) (hb : q = endpoint s w c d) (r t : F) :
    (∑ i ∈ s, w i * proj r (join (line t (a i) (c i)) (line t (b i) (d i)))) =
    quad t (proj r p) (proj r q) (∑ i ∈ s, w i * proj r (join (c i - a i) (d i - b i))) := by
  rw [ha, hb, parent, parent, ← accumulate]
  exact sum_congr rfl fun _ _ => congrArg (_ * ·) (bilinear ..)

/--
id: F0722
from: [I0152, F0410, F0720]
keywords: [grand product, GKR, endpoint reuse, sumcheck]

The scalar product tree needs only one difference sum when the previous pair is evaluated on the same suffix.
-/
theorem scalar (s : Finset I) (w a b c d : I → F)
    (p q : F) (ha : p = ∑ i ∈ s, w i * (a i * b i))
    (hb : q = ∑ i ∈ s, w i * (c i * d i)) (t : F) :
    (∑ i ∈ s, w i * (mix t (a i) (c i) * mix t (b i) (d i))) =
    quad t p q (∑ i ∈ s, w i * ((c i - a i) * (d i - b i))) := by
  rw [ha, hb, ← accumulate]
  apply sum_congr rfl
  intro i _
  rw [samples]
  unfold quad
  ring

/--
id: F0723
from: [I0152, F0511, F0512]
keywords: [split-eq, equality polynomial, weighted reduction]

Splitting a suffix weight factors one multiplication out of each inner sum.
-/
theorem suffix (s : Finset I) (b : Finset J) (lo : I → F) (hi : J → F) (f : J → I → F) :
    (∑ j ∈ b, ∑ i ∈ s, (hi j * lo i) * f j i) =
    ∑ j ∈ b, hi j * ∑ i ∈ s, lo i * f j i := by
  refine sum_congr rfl fun j _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => mul_assoc ..

/--
id: F0724
from: [I0152]
keywords: [sumcheck, equality factor, claim recovery, finite differences]

For a nonzero equality coordinate the previous claim replaces the second endpoint, even when the prefix vanishes.
-/
theorem message (p x t a b k v : F) (h : v = p*((1-x)*a+x*b)) (hx : x ≠ 0) :
    p * factor x t * quad t a b k =
    factor x t * (p*a + t*((v-p*a)/x) + t*(t-1)*(p*k)) := by
  have l : (v-p*a)/x = p*(b-a) := (div_eq_iff hx).mpr (by
    rw [h]
    ring)
  rw [l]
  unfold quad
  ring

/--
id: F0725
from: [I0152, F0724]
keywords: [sumcheck, zero equality coordinate, interpolation]

When the equality coordinate is zero the existing claim supplies the first endpoint and only the second needs computing.
-/
theorem atZero (p t a b k v : F) (h : v = p*((1-0)*a+0*b)) :
    p * factor 0 t * quad t a b k =
    (1-t) * (v + t*(p*b-v) + t*(t-1)*(p*k)) := by
  rw [h]
  unfold factor quad
  ring

/--
id: F0726
from: [I0152, F0722]
keywords: [grand product, common shift, small values]

The common evaluation challenge cancels from the leading term in the last scalar layer.
-/
theorem differences (a b c d z : F) :
    ((z-c)-(z-a))*((z-d)-(z-b)) = (a-c)*(b-d) := by ring

/--
id: F0727
from: [I0152, F0726]
keywords: [16-bit range, signed product, integer bound]

The product of two differences of 16-bit unsigned words has magnitude at most 65535 squared.
-/
theorem word (a b c d : ℤ)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (hc : 0 ≤ c ∧ c < 65536) (hd : 0 ≤ d ∧ d < 65536) :
    |(a-c)*(b-d)| ≤ 4294836225 := by
  rw [abs_mul]
  have u : |a-c| ≤ 65535 := abs_le.mpr (by omega)
  have v : |b-d| ≤ 65535 := abs_le.mpr (by omega)
  exact mul_le_mul u v (abs_nonneg _) (by norm_num)

/--
id: F0728
from: [I0152, F0721, F0722, F0724]
keywords: [operation count, product tree, carry, bilinear evaluation]

Summing the savings of three times the first-round width minus one over n nontrivial layers gives an exact count.
-/
theorem saved (n : ℕ) :
    (∑ i ∈ range n, (3 * 2^i - 1)) + (n + 3) = 3 * 2^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, pow_succ]
    have h : 0 < (2:ℕ)^n := by positivity
    omega

end Akita.TreeEndpoints
