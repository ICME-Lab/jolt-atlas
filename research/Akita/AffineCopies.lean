import Akita.ProjectedFractions
import Akita.PairedProduct

/-! I0358. Contract independent trial copies on the Boolean
indices, even when their differences depend on private data. -/
namespace Akita.AffineCopies
open Finset Suffix
noncomputable section
variable {F I J : Type*} [Field F]

/--
id: F2478
from: [I0358, F1479, F1992, E02642]
keywords: [copy axis, rank one, shared scalar, affine leaf, weighted product]

Take any number of trial coordinates together before the
last sumcheck. The other inputs may have unrelated slopes. -/
theorem contract (s : Finset J) (w a b R : J → F) (x : F) :
    (∑ j ∈ s, w j*((a j+b j*x)*R j)) =
      x*(∑ j ∈ s, w j*b j*R j) + ∑ j ∈ s, w j*a j*R j := by
  rw [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

def leaf (z u k c : F) := z-u+(u-k)*c

/--
id: F2479
from: [I0358, F2445, F2450, F2478, E02642]
keywords: [dummy tag, private bit, public coefficients, quadratic leaf]

One pair of independent dummy trials. The identity applies
even before the two submitted digits are known to be bits. -/
theorem dummy (z u t v a b x y h : F) :
    (1-h)*(leaf z u a x * leaf z u b y)+h*(leaf t v a x * leaf t v b y) =
      x*(((1-h)*(u-a)*(u-b)+h*(v-a)*(v-b))*y +
        ((1-h)*(u-a)*(z-u)+h*(v-a)*(t-v))) +
      (((1-h)*(z-u)*(u-b)+h*(t-v)*(v-b))*y +
        ((1-h)*(z-u)^2+h*(t-v)^2)) := by
  unfold leaf
  ring

/--
id: F2480
from: [I0358, F1994, F1995, F1996, F2391, F2478, E02642]
keywords: [affine correction, linear read, pending sum, one scalar, physical transpose]

Use P at the final point and Q for the deferred linear term.
After binding X, the only remaining target is an affine read
of the original x and R. No division by X is involved. -/
theorem transpose (s : Finset I) (v : Finset J) (P Q x : I → F)
    (w a b R : I → J → F) (X t : F) :
    X*(∑ i ∈ s, P i*(∑ j ∈ v, w i j*b i j*R i j)) +
      (∑ i ∈ s, Q i*(∑ j ∈ v, w i j*a i j*R i j)) +
      t*(∑ i ∈ s, P i*x i) =
    ∑ i ∈ s, ((∑ j ∈ v, w i j*(X*P i*b i j+Q i*a i j)*R i j)+t*P i*x i) := by
  rw [mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc t,← mul_assoc X,mul_sum,mul_sum,← sum_add_distrib]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

/--
id: F2481
from: [I0358, F2392, F2480, E02642]
keywords: [endpoint projection, fixed scalar, one field unit, adaptive claim]

A false terminal remains false except for at most one choice
after the first scalar has been supplied. -/
theorem finalRisk [Fintype F] [DecidableEq F] (S X L H R : F)
    (bad : S ≠ L*H+R) (s : Finset F) (h : ∀ t ∈ s, S+t*X=X*H+R+t*L) :
    bound (Q F) 1 s := by
  refine PairedProduct.mixBound S X (X*H+R) L ?_ s h
  by_cases e : X=L
  · exact .inl (e.symm ▸ bad)
  exact .inr e

def small (x : F) := x=0 ∨ x=1 ∨ x= -1

set_option maxHeartbeats 1200000 in
/--
id: F2482
from: [I0358, F2000, F2001, F2478, E02642, E02643]
keywords: [ternary alphabet, quadratic form, two products, affine obstruction]

Already on three values per source, two independent products
with nonzero weights cannot be one product of arbitrary affine
forms plus an affine remainder. Both factors may mix all inputs. -/
theorem twoProducts (a b p q r s u v w t f g i j k l m : F)
    (ha : a≠0) (hb : b≠0) (two : (2:F)≠0) :
    ¬ ∀ x y z h : F, small x → small y → small z → small h →
        a*x*y+b*z*h =
        (p*x+q*y+r*z+s*h+f)*(u*x+v*y+w*z+t*h+g)+i*x+j*y+k*z+l*h+m := by
  intro e
  have zero : small (0:F) := .inl rfl
  have one : small (1:F) := .inr (.inl rfl)
  have neg : small (-1:F) := .inr (.inr rfl)
  obtain ⟨x,y,z,eq,ne⟩ := AsymmetricLeaf.witness (-b/a) p q (r+s)
    (div_ne_zero (neg_ne_zero.mpr hb) ha)
  apply ne
  apply mul_left_cancel₀ ha
  rw [mul_zero]
  have repl : a*(x*y- -b/a*z^2) = a*x*y+b*z*z := by field_simp; ring
  rw [repl]
  have aux : a*x*y+b*z*z = (p*x+q*y+(r+s)*z)*(u*x+v*y+(w+t)*z) := by
    apply mul_left_cancel₀ two
    linear_combination
      (x^2-2*x*y-2*x*z)*e 1 0 0 0 one zero zero zero +
      x^2*e (-1) 0 0 0 neg zero zero zero +
      (y^2-2*x*y-2*y*z)*e 0 1 0 0 zero one zero zero +
      y^2*e 0 (-1) 0 0 zero neg zero zero +
      (z^2-2*x*z-2*y*z)*e 0 0 1 1 zero zero one one +
      z^2*e 0 0 (-1) (-1) zero zero neg neg +
      (2*x*y)*e 1 1 0 0 one one zero zero +
      (2*x*z)*e 1 0 1 1 one zero one one +
      (2*y*z)*e 0 1 1 1 zero one one one -
      (2*(x^2+y^2+z^2-x*y-x*z-y*z))*e 0 0 0 0 zero zero zero zero
  rw [aux,eq,zero_mul]

end
end Akita.AffineCopies
