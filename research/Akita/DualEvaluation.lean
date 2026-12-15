import Akita.CauchyTerminal
import Mathlib.Algebra.Polynomial.RingDivision

/-! I0295. Transpose the multiplications of a public product
tree, with one reusable sequence of coefficients at its root. -/
namespace Akita.DualEvaluation
open Finset Polynomial Lagrange
noncomputable section
variable {F I : Type*} [Field F]

def probe (P : F[X]) (n : ℕ) : F[X] →ₗ[F] F :=
  (lcoeff F n).comp (modByMonicHom P)

def entry (L : F[X] →ₗ[F] F) (g : F[X]) (k : ℕ) := L (g*X^k)

/--
id: F2056
from: [I0295, F2050, E02393, E02395]
keywords: [transposed multiplication, linear functional, middle product, public sibling]

The coefficients of the sibling multiply the parent slice.
This identity needs no distinctness hypothesis on the points. -/
theorem descend (L : F[X] →ₗ[F] F) (g d : F[X]) (k : ℕ) :
    entry L (g*d) k =
      ∑ j ∈ range (d.natDegree+1), d.coeff j*entry L g (k+j) := by
  unfold entry
  conv_lhs => rw [d.as_sum_range_C_mul_X_pow,mul_sum,sum_mul,map_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [show g*(C (d.coeff i)*X^i)*X^k=C (d.coeff i)*(g*X^(k+i)) by rw [pow_add];ring,
    C_mul',map_smul,smul_eq_mul]

/--
id: F2057
from: [I0295, F2056, E02395]
keywords: [root convolution, precomputed coefficients, polynomial multiplication]

One slice of a single sequence suffices to starting every
root entry for any input polynomial. -/
theorem starting (L : F[X] →ₗ[F] F) (f : F[X]) (k : ℕ) :
    entry L f k =
      ∑ j ∈ range (f.natDegree+1), f.coeff j * L (X^(k+j)) := by
  simpa only [one_mul,entry] using descend L 1 f k

/--
id: F2058
from: [I0295, F2056, E02395]
keywords: [precomputation, recurrence, characteristic polynomial, monic]

Root constants after the initial unit pulse follow a monic
recurrence. It only involves the public point set. -/
theorem recurrence (P : F[X]) (mon : P.Monic) (n k : ℕ) :
    probe P n (X^(k+P.natDegree)) =
      -∑ j ∈ range P.natDegree, P.coeff j*probe P n (X^(k+j)) := by
  have z : entry (probe P n) P k=0 := by
    change (P * X^k %ₘ P).coeff n=0
    rw [(modByMonic_eq_zero_iff_dvd mon).mpr (dvd_mul_right _ _),coeff_zero]
  rw [starting,sum_range_succ,show P.coeff P.natDegree = 1 from mon,one_mul] at z
  linear_combination z

/--
id: F2059
from: [I0295, F2058, E02395]
keywords: [coefficient impulse, root initialization, monic remainder]

Below the degree the constants give a single unit pulse at
the requested coefficient. -/
theorem pulse (P : F[X]) (mon : P.Monic) (n j : ℕ) (small : j < P.natDegree) :
    probe P n (X^j) = if n=j then 1 else 0 := by
  change (X^j %ₘ P).coeff n = _
  have lt : (X^j : F[X]).degree < P.degree := by
    rw [degree_X_pow,degree_eq_natDegree mon.ne_zero]
    exact_mod_cast small
  rw [(modByMonic_eq_self_iff mon).mpr lt,coeff_X_pow]

/--
id: F2060
from: [I0295, F2050, F2056, E02395]
keywords: [leaf value, quotient ring, polynomial remainder, monic complement]

Multiplication by the complementary factors reduces any
polynomial to its value at the remaining point times those
factors, including at zero and at repeated points. -/
theorem leaf (p g : F[X]) (a : F) (mg : g.Monic) :
    probe ((X-C a)*g) g.natDegree (p*g) = p.eval a := by
  let P := (X-C a)*g
  have mon : P.Monic := (monic_X_sub_C a).mul mg
  have div : P ∣ p*g-C (p.eval a)*g := by
    rw [← sub_mul]
    exact mul_dvd_mul_right X_sub_C_dvd_sub_C_eval _
  have same : probe P g.natDegree (p*g)=probe P g.natDegree (C (p.eval a)*g) := by
    change (p*g %ₘ P).coeff _ = (C (p.eval a)*g %ₘ P).coeff _
    rw [modByMonic_eq_of_dvd_sub mon div]
  have lt : g.degree < P.degree := by
    rw [degree_eq_natDegree mg.ne_zero,degree_eq_natDegree mon.ne_zero,
      show P=(X-C a)*g by rfl,natDegree_mul (monic_X_sub_C _).ne_zero mg.ne_zero,
      natDegree_X_sub_C]
    exact_mod_cast (show g.natDegree < 1+g.natDegree by omega)
  have unit : probe P g.natDegree g=1 := by
    change (g %ₘ P).coeff _ = _
    rw [(modByMonic_eq_self_iff mon).mpr lt]
    exact mg
  rw [same,C_mul',map_smul,unit,smul_eq_mul,mul_one]

/--
id: F2061
from: [I0295, F2056, F2060, E02395]
keywords: [subproduct tree, transposed descent, evaluation at every point]

The last coefficient of the root remainder produces the same
scalar at every singleton leaf as ordinary evaluation. -/
theorem finish [DecidableEq I] (s : Finset I) (a : I → F) (f : F[X])
    (i : I) (hi : i ∈ s) :
    entry (probe (nodal s a) (#s-1)) (f*nodal (s.erase i) a) 0=f.eval (a i) := by
  rw [entry,pow_zero,mul_one,nodal_eq_mul_nodal_erase hi,
    ← card_erase_of_mem hi,← natDegree_nodal (v:=a)]
  exact leaf _ _ _ nodal_monic

/--
id: F2062
from: [I0295, F2056, F2057, E02395]
keywords: [rectangular table, sibling length, root sequence length]

The needed coefficient range includes the leading term of a
full degree denominator without growing the tree width. -/
theorem spans (m n k j : ℕ) (key : k < m) (coeff : j ≤ n) :
    k+j < m+n ∧ j ≤ m+n-1 := by omega

/--
id: F2063
from: [I0295, F2056, F2062, E02395]
keywords: [middle product, reversed coefficients, sliced convolution]

Reversing the fixed operand locates every transposed product
at a consecutive output position of an ordinary convolution. -/
theorem middle (d : ℕ) (a b : ℕ → F) (k : ℕ) :
    (∑ j ∈ range (d+1), a j*b (k+j)) =
      ∑ j ∈ range (d+1), a (d-j)*b (k+d-j) := by
  rw [← sum_range_reflect (fun j => a (d-j)*b (k+d-j)) (d+1)]
  refine sum_congr rfl fun i hi => ?_
  have h := mem_range.mp hi
  rw [show d-(d+1-1-i)=i by omega,show k+d-(d+1-1-i)=k+i by omega]

/--
id: F2064
from: [I0295, F2063, E02396]
keywords: [transposed Karatsuba, middle product, three multiplications]

A single coefficient of both halves needs only three short
products, each of which is itself a middle product on slices. -/
theorem three (s : Finset I) (a b x y z : I → F) :
    let u := ∑ j ∈ s, a j*(x j+y j)
    let v := ∑ j ∈ s, b j*(y j+z j)
    let w := ∑ j ∈ s, (b j-a j)*y j
    u+w = (∑ j ∈ s, (a j*x j+b j*y j)) ∧
      v-w = (∑ j ∈ s, (a j*y j+b j*z j)) := by
  dsimp only
  rw [← sum_add_distrib,← sum_sub_distrib]
  constructor <;> exact sum_congr rfl fun _ _ => by ring

/--
id: F2065
from: [I0295, F2064, E02396]
keywords: [arithmetic progression, second difference, norm, quadratic field]

Across an arithmetic progression the norm of a denominator in
the quadratic extension has constant second difference. A fixed
weighted numerator has constant first difference. -/
theorem scan (x y v h : F) :
    ((x+2*h)^2-2*y^2)-2*((x+h)^2-2*y^2)+(x^2-2*y^2)=2*h^2 ∧
    v*(x+h)-v*x=v*h := by
  constructor <;> ring

end
end Akita.DualEvaluation
