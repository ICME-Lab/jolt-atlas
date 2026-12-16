import Akita.AffineChannels

/-! I0454. Polynomial substitutes for a subset of gated products.
A weighted projection reduces along time and reads the input once. -/
namespace Akita.BilinearUnits
open Finset
open AffineChannels
variable {I J L : Type*} [Fintype I] [Fintype J] [Fintype L]
variable {F : Type*} [CommRing F]

def join (t a b : F) := (1-t)*a+t*b

def slope (w s t a b c d : F) :=
  s*(b-a)*join w c d + t*(d-c)*join w a b
def curve (w a b c d : F) := w*(1-w)*(b-a)*(d-c)

/--
id: F3095
from: [I0454, F0734, F1856, F2893, E03203, E03204, E03205]
keywords: [time fold, heterogeneous weights, weighted product, variance, quadratic interpolation]

The incoming Boolean mean is the sum of the constant and
quadratic coefficients for any factorization of the variance. -/
theorem line (w r s t a b c d : F) (var : s*t=w*(1-w)) :
    join (w+s*r) a b * join (w+t*r) c d =
      join w (a*c) (b*d) + r*slope w s t a b c d + (r^2-1)*curve w a b c d := by
  unfold slope curve join
  linear_combination r^2*(b-a)*(d-c)*var

/--
id: F3096
from: [I0454, F3095, E03205]
keywords: [time polynomial, unequal coordinates, weighted curvature, sumcheck message]

A single slope and curvature serve every remaining position,
hidden channel and layer, even with distinct time directions. -/
theorem fold (r : F) (q w s t a b c d : J → F)
    (var : ∀ j, s j*t j=w j*(1-w j)) :
    (∑ j, q j * (join (w j+s j*r) (a j) (b j) * join (w j+t j*r) (c j) (d j))) =
      (∑ j, q j * join (w j) (a j*c j) (b j*d j)) +
      r*(∑ j, q j * slope (w j) (s j) (t j) (a j) (b j) (c j) (d j)) +
      (r^2-1)*(∑ j, q j * curve (w j) (a j) (b j) (c j) (d j)) := by
  simp only [mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rw [line _ _ _ _ _ _ _ _ (var j)]
  ring

/--
id: F3097
from: [I0454, F3088, F3096, E03203]
keywords: [quadratic terminal, time direction, bilinear MLP, projected input]

For a common direction after the time folds, a single interpolated
row gives both factors of the hidden product. -/
theorem terminal (x : I → L → F) (g u : J → L → F) (v : J → F) (p : I → F) :
    (∑ j, v j * (∑ i, p i * dot (x i) (u j)) * (∑ i, p i * dot (x i) (g j))) =
    ∑ j, v j * dot (tap p x) (u j) * dot (tap p x) (g j) := by
  have e (z : L → F) : (∑ i, p i * dot (x i) z) = dot (tap p x) z := by
    simpa [affine] using AffineChannels.linear p x z z 1 0 0
  simp_rw [e]

private theorem scaled (a : ℤ) (x y : L → ℤ) :
    a * dot x y = ∑ i, a * (x i * y i) := by rw [dot, mul_sum]

def reflRow (x u : L → ℤ) (i : L) := 2 * dot x u * x i - dot x x * u i

/--
id: F3098
from: [I0454, E03204]
keywords: [Buzano inequality, scaled reflection, integer Gram, squared norm]

The integer reflection needs no normalization, even at zero. -/
theorem reflection (x u : L → ℤ) :
    dot (reflRow x u) (reflRow x u) = (dot x x)^2 * dot u u := by
  calc
    _ = 4*(dot x u)^2*dot x x - 4*dot x u*dot x x*dot x u + (dot x x)^2*dot u u := by
      rw [scaled _ x x, scaled _ x u, scaled _ u u, ← sum_sub_distrib, ← sum_add_distrib, dot]
      unfold reflRow
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by ring

/--
id: F3099
from: [I0454, F3098, E03204]
keywords: [Householder reflection, signed correlation, product of projections, Buzano inequality]

The correlation with another signed column separates out twice
the product to be bounded and a known scalar. -/
theorem chord (x u g : L → ℤ) :
    2*(dot x u * dot x g) = dot (reflRow x u) g + dot x x * dot u g := by
  rw [← mul_assoc, scaled _ x g, scaled _ u g, show dot (reflRow x u) g = ∑ i, reflRow x u i * g i from rfl, ← sum_add_distrib]
  unfold reflRow
  apply sum_congr rfl
  intro i _
  ring

/--
id: F3100
from: [I0454, F1114, F3019, F3020, F3098, F3099, E03204]
keywords: [Buzano inequality, integer square root, bilinear gate, angle, accumulator bound]

A single square root of a model quantity bounds the first term.
The product cap improves for weakly correlated columns. -/
theorem product (x u g : L → ℤ) (R m : ℤ) (hm : 0 ≤ m)
    (row : dot x x ≤ R^2)
    (bound : (R^2)^2 * dot u u * dot g g < (m+1)^2) :
    2*|dot x u * dot x g| ≤ m + R^2*|dot u g| := by
  have nn (z : L → ℤ) : 0 ≤ dot z z :=
    sum_nonneg fun i _ => mul_self_nonneg _
  have cs : (dot (reflRow x u) g)^2 ≤ dot (reflRow x u) (reflRow x u) * dot g g := by
    simpa only [dot, pow_two] using sum_mul_sq_le_sq_mul_sq univ (reflRow x u) g
  rw [reflection] at cs
  have sq := (cs.trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (nn x) row 2) (nn u)) (nn g))).trans_lt bound
  have c : |dot (reflRow x u) g| ≤ m := by
    by_contra! bad
    have z := pow_le_pow_left₀ (by omega : 0 ≤ m+1)
      (show m+1 ≤ |dot (reflRow x u) g| by omega) 2
    rw [sq_abs] at z
    exact sq.not_ge z
  have two : |(2:ℤ)| = 2 := by decide
  calc
    _ = |2*(dot x u * dot x g)| := by rw [abs_mul (2:ℤ),two]
    _ ≤ |dot (reflRow x u) g| + |dot x x*dot u g| := by rw [chord]; apply abs_add_le
    _ ≤ _ := by
      rw [abs_mul,abs_of_nonneg (nn x)]
      exact add_le_add c (mul_le_mul_of_nonneg_right row (abs_nonneg _))

/--
id: F3101
from: [I0454, F3097, E03204]
keywords: [polynomial substitute, odd difference, even part, approximation obstruction]

Any constant plus linear plus quadratic has a vanishing finite
difference on four points of a ray, regardless of the hidden width. -/
theorem oddPart (c b a : F) :
    let f := fun t : F => c+b*t+a*t^2
    f 2-f (-2) = 2*(f 1-f (-1)) := by
  dsimp
  ring

/--
id: F3102
from: [I0454, F3101, E03204]
keywords: [SwiGLU, four point bound, Q10 lookup, uniform error, quadratic surrogate]

At Q10 labels 749, −275, 1804 and −244, the product with
unit-scale signed Up along the same ray has a large uniform gap. -/
theorem obstruction (a b c d e : ℤ) (eq : c-d=2*(a-b))
    (p : |a-749| ≤ e) (n : |b-275| ≤ e)
    (q : |c-3608| ≤ e) (m : |d-488| ≤ e) : 362 ≤ e := by
  rw [abs_le] at p n q m
  omega

end Akita.BilinearUnits
