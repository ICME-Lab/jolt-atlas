import Akita.AttentionRows
import Akita.ExtremalMark

/-! I0288. One public numerator and one arbitrary weighted
numerator in a paired lookup. Preserve the first sibling difference. -/
namespace Akita.AsymmetricLeaf
open Finset LowProjection WeightedRound
noncomputable section
variable {F I J : Type*} [Field F]

/--
id: F1990
from: [I0288, I0286, F1497, E02339]
keywords: [weighted lookup, common denominator, paired keys]

The public component may be different for each cell. Its value
and both weights must already be fixed at the pole draw. -/
theorem ratio (r μ a b z : F) (ha : z-a ≠ 0) (hb : z-b ≠ 0) :
    r/(z-a)+μ/(z-b) = (r*(z-b)+μ*(z-a))/((z-a)*(z-b)) := by
  field_simp

/--
id: F1991
from: [I0288, F1472, F1479, F1990]
keywords: [two poles, sibling secant, projected denominator, public shift]

Both weights are independent of the two poles. Interpolation
of a paired numerator requires no correction at all. -/
theorem secant (r μ a b z t x : F) :
    mix x (r*(z-b)+μ*(z-a)) (r*(t-b)+μ*(t-a)) =
      r*(mix x z t-b)+μ*(mix x z t-a) ∧
    mix x ((z-a)*(z-b)) ((t-a)*(t-b))-x*(1-x)*(t-z)^2 =
      (mix x z t-a)*(mix x z t-b) := by
  unfold mix
  constructor <;> ring

/--
id: F1992
from: [I0288, I0286, I0287, E02354]
keywords: [complete the product, affine remainder, asymmetric leaf]

The mixed projection decomposes into one quadratic product and
an affine correction with no b. No division by the mixer is needed. -/
theorem leaf (z a b μ r l : F) :
    (z-a)*(z-b)+l*(r*(z-b)+μ*(z-a)) =
      (z-a+l*r)*(z-b+l*μ)-l^2*r*μ := by ring

/--
id: F1993
from: [I0288, F1992, E02354]
keywords: [public first weight, affine correction, weighted sum, masked padding]

Take the old weighted sum before extending the factors of the
product. A zero first weight on padding needs no extra correction. -/
theorem defer (s : Finset I) (c a b μ r : I → F) (z l : F) :
    (∑ i ∈ s, c i*((z-a i)*(z-b i)+l*(r i*(z-b i)+μ i*(z-a i)))) =
      (∑ i ∈ s, c i*((z-a i+l*r i)*(z-b i+l*μ i))) -
      l^2*∑ i ∈ s, c i*r i*μ i := by
  rw [mul_sum,← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [leaf]
  ring

/--
id: F1994
from: [I0288, F0734, F1993, E02356]
keywords: [known siblings, projected correction, first curvature, weighted sumcheck]

Keep both full siblings until the first draw. Only the product
curvature is needed. The correction now uses the new first coordinate
and the old suffix. -/
theorem first (s : Finset I) (w a b c d : I → F) (x t u v : F) :
    let p := (∑ i ∈ s, w i*(a i*b i))+u
    let q := (∑ i ∈ s, w i*(c i*d i))+v
    update x ((1-x)*p+x*q) (q-p) (∑ i ∈ s, w i*((c i-a i)*(d i-b i))) t =
      (∑ i ∈ s, w i*(mix t (a i) (c i)*mix t (b i) (d i)))+mix t u v := by
  have h := scalarRound s w a b c d _ _ x t rfl rfl
  dsimp only
  rw [← h]
  unfold update mix
  ring

def trail (s : F) : List (F × F × F × F) → F
  | [] => s
  | (x,d,c,t)::xs => trail (update x s d c t) xs

/--
id: F1995
from: [I0288, F0731, F1857, E02356]
keywords: [normalized sumcheck, pending scalar, equality weights]

The pending term passes through every remaining equality round
with unit coefficient, even for nonrandomly chosen messages. -/
theorem keep (s u : F) (xs : List (F × F × F × F)) :
    trail (s+u) xs = trail s xs + u := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    rcases x with ⟨a,b,c,t⟩
    have h : update a (s+u) b c t = update a s b c t + u := by unfold update;ring
    rw [trail,trail,h,ih]

/--
id: F1996
from: [I0288, I0285, I0287, F1992, F1995, E02354]
keywords: [terminal claim, affine continuation, public weight, old point]

Binding one terminal a value leaves one b read and a single
combined coefficient on the two projections of every μ. -/
theorem terminal (s : Finset I) (y x a b μ r : I → F) (z l A : F)
    (mass : ∑ i ∈ s, x i=1) (binding : ∑ i ∈ s, x i*a i=A) :
    let P := z-A+l*(∑ i ∈ s, x i*r i)
    (∑ i ∈ s, x i*(z-a i+l*r i))*(∑ i ∈ s, x i*(z-b i+l*μ i))
      -l^2*(∑ i ∈ s, y i*r i*μ i) =
    P*z-P*(∑ i ∈ s, x i*b i) + ∑ i ∈ s, (P*l*x i-l^2*y i*r i)*μ i := by
  have eq (u v : I → F) : (∑ i ∈ s, x i*(z-u i+l*v i)) =
      z-(∑ i ∈ s, x i*u i)+l*∑ i ∈ s, x i*v i := by
    have tr (i : I) : x i*(z-u i+l*v i) = x i*z-x i*u i+l*(x i*v i) := by ring
    simp_rw [tr]
    rw [sum_add_distrib,sum_sub_distrib,← sum_mul,← mul_sum,mass,one_mul]
  dsimp only
  rw [eq,eq,binding]
  have mv : ∀ i, ((z-A+l*(∑ j ∈ s, x j*r j))*l*x i-l^2*y i*r i)*μ i =
      (z-A+l*(∑ j ∈ s, x j*r j))*l*(x i*μ i)-l^2*(y i*r i*μ i) := by intro i;ring
  simp_rw [mv]
  rw [sum_sub_distrib,← mul_sum,← mul_sum]
  ring

/--
id: F1997
from: [I0288, F1956, F1957, F1996, E02354]
keywords: [two masks, one value product, causal scan, private scale]

The two masks lead to just one projected value and one mass
per row before multiplying by the shared scale. -/
theorem pairScan [Fintype J] (x y V : J → F) (p q A U P S o : F) :
    (∑ j, (p*x j+q*y j)*AttentionRows.w A U P S o (V j)) =
      2*A*S*(p*(∑ j, x j*V j)+q*∑ j, y j*V j) +
      (p*(∑ j, x j)+q*∑ j, y j)*(S*(A*(1-2*o)+U)+P) := by
  rw [AttentionRows.scan]
  simp only [add_mul,mul_assoc,sum_add_distrib,← mul_sum]

/--
id: F1998
from: [I0288, I0254, I0271, E02344, E02345]
keywords: [gated product, affine up value, private expert weight, row transpose]

An affine table weight with a row-dependent private multiplier
needs only one additional product per row after the leaf. -/
theorem gate (s : Finset I) (m p q r a : I → F) (v : F) :
    (∑ i ∈ s, m i*(p i+(q i+v*r i)*a i)) =
    (∑ i ∈ s, m i*p i)+(∑ i ∈ s, m i*q i*a i)+v*(∑ i ∈ s, m i*r i*a i) := by
  rw [mul_sum,← sum_add_distrib,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1999
from: [I0288, F1833, E02355]
keywords: [quadratic form, double weighting, mixed numerator, change of variables]

When both numerator weights depend on one free scalar, a
triangular substitution separates a residual square. -/
theorem normal (x y z l c d : F) :
    let A := x-l*c*z
    let B := y-l*d*z
    A*B+l*(c*z*B+d*z*A) = x*y-l^2*c*d*z^2 := by dsimp;ring

/--
id: F2000
from: [I0288, F1999, E02355]
keywords: [quadratic obstruction, affine fibers, product rank, kernel]

Every single linear observation has a kernel direction with
nonzero homogeneous quadratic part when the square survives. -/
theorem witness (k p q r : F) (ne : k≠0) :
    ∃ x y z : F, p*x+q*y+r*z=0 ∧ x*y-k*z^2 ≠ 0 := by
  by_cases a : p=0
  · by_cases b : q=0
    · exact ⟨1,1,0,by simp [a,b],by simp⟩
    · exact ⟨0,-r,q,by ring,by simp [ne,b]⟩
  · exact ⟨-r,0,p,by ring,by simp [ne,a]⟩

/--
id: F2001
from: [I0288, F2000, E02355]
keywords: [one multiplication, affine factors, odd characteristic, impossibility]

A single product of affine forms and an affine summand cannot
represent this quadratic on free variables in odd characteristic. -/
theorem obstruction (k p q r u v w f g h i j m : F) (ne : k≠0) (two : (2:F)≠0) :
    ¬ ∀ x y z : F, x*y-k*z^2 =
      (p*x+q*y+r*z+f)*(u*x+v*y+w*z+g)+h*x+i*y+j*z+m := by
  intro eq
  obtain ⟨x,y,z,zero,bad⟩ := witness k p q r ne
  apply bad
  apply mul_left_cancel₀ two
  rw [mul_zero]
  have e := eq x y z
  have e' := eq (-x) (-y) (-z)
  rw [zero] at e
  rw [show p*(-x)+q*(-y)+r*(-z)=0 by linear_combination -zero] at e'
  linear_combination e+e'-2*eq 0 0 0

/--
id: F2002
from: [I0288, F1992, F2000, E02355]
keywords: [one product, mixed application, second difference, necessity]

Even in the asymmetric case an unrestricted product has a
nonzero second difference. One product suffices and zero do not. -/
theorem need (z r μ l : F) :
    let f := fun a b => (z-a)*(z-b)+l*(r*(z-b)+μ*(z-a))
    f 1 1 - f 1 0 - f 0 1 + f 0 0 = 1 := by dsimp;ring

end
end Akita.AsymmetricLeaf
