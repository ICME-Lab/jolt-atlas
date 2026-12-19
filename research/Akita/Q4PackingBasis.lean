import Akita.Q4SetupPrefix

/-! I0811. Quadratic basis in the trace receiver. In the
dimension 128 ring, the element u below is X to the power 32. -/
namespace Akita.Q4PackingBasis
open Q4Field Q4Anchor
open scoped Q4Field
noncomputable section
variable {R : Type*} [CommRing R] [Algebra Base R] (u : R)

/--
id: F6712
from: [I0811, F5915, F6711]
keywords: [quadratic algebra, trace basis, square root, packing, identity]

The generator of the ring subfield in Section 3.1 satisfies
the same equation as the application's marked element.
-/
theorem root (hu : u^4= -1) :
    (u-u^3)*(u-u^3)=(2:Base) • (1:R)+(0:Base) • (u-u^3) := by
  simp only [Algebra.smul_def,map_ofNat,map_zero,zero_mul,add_zero,mul_one]
  linear_combination (u^2-2)*hu

def embed (hu : u^4= -1) : E →ₐ[Base] R :=
  QuadraticAlgebra.lift ⟨_,root u hu⟩

/--
id: F6713
from: [I0811, F5915, F6712]
keywords: [coefficient field, marked element, unital embedding, full algebra]

The quadratic application field embeds by this choice of
generator in every nontrivial receiving algebra.
-/
theorem subfield [Nontrivial R] (hu : u^4= -1) :
    Function.Injective (embed u hu) ∧ embed u hu mark=u-u^3 := by
  refine ⟨(embed u hu).injective,?_⟩
  change (0:Base) • (1:R)+(1:Base) • (u-u^3)=_
  simp

/--
id: F6714
from: [I0811, F6712, F6713]
keywords: [two banks, actual basis, coefficient permutation, paired signs]

The two shifted images give the four coefficients in order
at one position of the two banks. No conjugation is implicit.
-/
theorem banks (hu : u^4= -1) (a b : E) :
    embed u hu a+u^2*embed u hu b=
      algebraMap Base R a.re+u*algebraMap Base R (a.im+b.im)+
      u^2*algebraMap Base R b.re+u^3*algebraMap Base R (b.im-a.im) := by
  change a.re • (1:R)+a.im • (u-u^3)+u^2*(b.re • (1:R)+b.im • (u-u^3))=_
  simp only [Algebra.smul_def,map_add,map_sub]
  linear_combination (-u*algebraMap Base R b.im)*hu

/--
id: F6715
from: [I0811, F6701, F6714]
keywords: [tensor handoff, packed digits, inverse, factor two]

The packed coefficients use an identity source map. They
can be decoded without any shortness condition, and on
the honest radix-eight alphabet their magnitudes are at most eight.
-/
theorem read :
    (∀ a b : Base, ((a+b)-(b-a))/2=a ∧ ((a+b)+(b-a))/2=b) ∧
    (∀ a b : ℤ, digit 8 a → digit 8 b → |a+b|≤8 ∧ |b-a|≤8) := by
  constructor
  · intro a b
    have h : (2:Base)≠0 := by decide
    constructor <;> apply (div_eq_iff h).mpr <;> ring
  intro a b ha hb
  have x := Q4NormBound.digits.2.2.2.2.2.2.1 _ ha
  have y := Q4NormBound.digits.2.2.2.2.2.2.1 _ hb
  simp only [abs_le] at x y ⊢
  omega

end
end Akita.Q4PackingBasis
