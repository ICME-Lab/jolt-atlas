import Akita.LevelProduct

/-! I0535. One ordinary multilinear evaluation for four independent
registered slots after a quadratic restriction. -/
namespace Akita.LevelModel
open Polynomial Finset
noncomputable section
variable {F I : Type*} [Field F]

def square (a b c d x y : F) :=
  (1-x)*((1-y)*a+y*b)+x*((1-y)*c+y*d)

/--
id: F3592
from: [I0535, E03746, E03747]
keywords: [two bit evaluation, rank one, determinant, model digits]

A single scaled multilinear point with these four independent
coefficients would have to pass the determinant test.
-/
theorem obstruction (B z x y w : F)
    (a : w*(1-x)*(1-y)=1) (b : w*(1-x)*y=B)
    (c : w*x*(1-y)=z) (d : w*x*y=z^2) : z=0 ∨ z=B := by
  have h : w*(1-x)*(1-y)*(w*x*y) = w*(1-x)*y*(w*x*(1-y)) := by ring
  rw [a,b,c,d,one_mul] at h
  exact (mul_eq_zero.mp (show z*(z-B)=0 by linear_combination h)).imp id sub_eq_zero.mp

/--
id: F3593
from: [I0535, E03747, E03748]
keywords: [affine line, geometric factors, coefficient read, zero denominator]

A finite line with nonzero slope exists for every column challenge z
whenever the base radix is different from minus one.
-/
theorem chart (B z : F) (unit : 1+B ≠ 0) :
    ∃ a b : F, b ≠ 0 ∧ (1+B+(z+z^2))*a+(z+z^2)*b=B+z^2 ∧
      (1+B+(z+z^2) ≠ 0 ∨ z+z^2 ≠ 0) := by
  by_cases h : 1+B+(z+z^2)=0
  · have r : z+z^2 ≠ 0 := fun e => unit (by rw [e,add_zero] at h; exact h)
    have s : B+z^2 ≠ 0 := by
      intro e
      have zz : z = -1 := by linear_combination h-e
      apply unit
      rw [zz] at e
      linear_combination e
    refine ⟨0,(B+z^2)/(z+z^2),div_ne_zero s r,?_,.inr r⟩
    rw [mul_zero,zero_add,mul_div_cancel₀ _ r]
  · refine ⟨(B+z^2-(z+z^2))/(1+B+(z+z^2)),1,one_ne_zero,?_,.inl h⟩
    rw [mul_one,mul_div_cancel₀ _ h,sub_add_cancel]

def poly (u v w : F) := C u+C v*X+C w*X^2
def low (a p q : F) := p+a*(q-p)
def mid (a b p q r s : F) := r-p+a*(s-r-q+p)+b*(q-p)
def high (b p q r s : F) := b*(s-r-q+p)
def line (a b p q r s : F) :=
  poly (low a p q) (mid a b p q r s) (high b p q r s)

/--
id: F3594
from: [I0535, F3593, E03748]
keywords: [model digit, multilinear extension, quadratic restriction, polynomial evaluation]

Check the quadratic on the line with one ordinary Boolean-cube extension.
-/
theorem onLine (a b p q r s t : F) :
    (line a b p q r s).eval t = square p q r s t (a+b*t) := by
  simp only [line,poly,eval_add,eval_mul,eval_C,eval_X,eval_pow,low,mid,high,square]
  ring

/--
id: F3595
from: [I0535, F3593, F3594, E03748]
keywords: [two slots, base decomposition, level coefficient, model read]

The indicated three moments of the line return both base slots and
both refinements exactly.
-/
theorem target (B z a b p q r s : F) (hb : b ≠ 0)
    (choice : (1+B+(z+z^2))*a+(z+z^2)*b=B+z^2) :
    (1+B+(z+z^2))*low a p q + (z+z^2)*mid a b p q r s +
      (z^2-a*(z+z^2))/b*high b p q r s =
      p+B*q+z*r+z^2*s := by
  unfold low mid high
  rw [← mul_assoc,div_mul_cancel₀ _ hb]
  linear_combination (q-p)*choice

/--
id: F3596
from: [I0535, I0111, F3594, E03747, E03748]
keywords: [grouped opening, linear combination, shared line, level model]

A linear combination of fixed four-slot tables uses the same line.
-/
theorem combine (u p q r s : I → F) (a b t : F) (D : Finset I) :
    (line a b (∑ i ∈ D, u i*p i) (∑ i ∈ D, u i*q i)
      (∑ i ∈ D, u i*r i) (∑ i ∈ D, u i*s i)).eval t =
    ∑ i ∈ D, u i*square (p i) (q i) (r i) (s i) t (a+b*t) := by
  rw [onLine]
  simp only [square,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

private theorem deg (u v w : F) : (poly u v w).natDegree ≤ 2 := by
  unfold poly
  refine natDegree_add_le_of_degree_le (natDegree_add_le_of_degree_le (by simp) ?_) ?_
  · exact (natDegree_C_mul_le _ _).trans (by simp)
  · exact (natDegree_C_mul_le _ _).trans (by simp)

private theorem unique (u v w x y z : F) (h : poly u v w = poly x y z) :
    u=x ∧ v=y ∧ w=z := by
  have c (i : ℕ) := congrArg (fun f : F[X] => f.coeff i) h
  have k := And.intro (c 0) (And.intro (c 1) (c 2))
  simpa [poly,coeff_add,coeff_C,coeff_C_mul,coeff_X_pow,coeff_X] using k

/--
id: F3597
from: [I0535, F1806, F3594, F3595, E03747, E03748]
keywords: [degree two, projected opening, false target, independent challenge]

After the three submitted coefficients are fixed, a false target
agrees with true evaluations at no more than two points.
-/
theorem risk (B z a b p q r s u v w : F) (hb : b ≠ 0)
    (choice : (1+B+(z+z^2))*a+(z+z^2)*b=B+z^2)
    (bad : (1+B+(z+z^2))*u+(z+z^2)*v+(z^2-a*(z+z^2))/b*w ≠
      p+B*q+z*r+z^2*s)
    (D : Finset F) (ok : ∀ t ∈ D, (poly u v w).eval t =
      square p q r s t (a+b*t)) : D.card ≤ 2 := by
  by_contra! h
  have eq : poly u v w = line a b p q r s := by
    refine eq_of_natDegree_lt_card_of_eval_eq' _ _ D ?_
      (lt_of_le_of_lt (max_le (deg ..) (deg ..)) h)
    exact fun t ht => (ok t ht).trans (onLine ..).symm
  obtain ⟨hu,hv,hw⟩ := unique u v w (low a p q) (mid a b p q r s) (high b p q r s) eq
  rw [hu,hv,hw] at bad
  exact bad (target _ _ _ _ _ _ _ _ hb choice)

end
end Akita.LevelModel
