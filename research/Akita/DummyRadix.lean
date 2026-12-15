import Akita.DummyDigits
import Mathlib.LinearAlgebra.Lagrange

/-! I0352. A d+1 choice count position. Work over F[Z][Y] to
rule out every off-grid value without sampling an auxiliary point. -/
namespace Akita.DummyRadix
open Finset
noncomputable section
variable {F : Type*} [Field F] {d : ℕ}
abbrev Grid (d : ℕ) := Fin (d+1)
abbrev Bi (F : Type*) [Field F] := MvPolynomial (Fin 2) F

def weight (v : Grid d → F) (c : F) (j : Grid d) :=
  (Lagrange.basis univ v j).eval c

/--
id: F2452
from: [I0352, F0110, F0604, E02625]
keywords: [radix digit, Lagrange interpolation, signed grid, off-grid coefficients]

At an allowed digit exactly one coefficient is active. Off
the grid every coefficient is nonzero. The grid is arbitrary. -/
theorem weights (v : Grid d → F) (inj : Function.Injective v) (j : Grid d) :
    (Lagrange.basis univ v j).natDegree=d ∧
    (∀ i, weight v (v i) j=if j=i then 1 else 0) ∧
    (∀ c, (∀ i, c≠v i) → weight v c j≠0) := by
  refine ⟨by simpa [Grid] using Lagrange.natDegree_basis inj.injOn (mem_univ j),?_,?_⟩
  · intro i
    split
    · subst i
      exact Lagrange.eval_basis_self inj.injOn (mem_univ _)
    · exact Lagrange.eval_basis_of_ne (by assumption) (mem_univ _)
  · intro c off
    rw [weight,Lagrange.basis,Polynomial.eval_prod]
    refine prod_ne_zero_iff.mpr fun i hi => ?_
    have n := inj.ne (mem_erase.mp hi).1.symm
    simp [Lagrange.basisDivisor,sub_ne_zero.mpr n,sub_ne_zero.mpr (off i)]

open MvPolynomial in
def term (d : ℕ) (a : F) (j : Grid d) : Bi F :=
  (X 0-C a)^(d-j.val)*X 1^j.val

open MvPolynomial in
def digit (v : Grid d → F) (a c : F) :=
  ∑ j, C (weight v c j)*term d a j

open MvPolynomial in
/--
id: F2453
from: [I0352, F2442, F2452, E02625]
keywords: [homogeneous digit, total degree, scaled dummy, honest encoding]

Index j counts dummy copies. The remaining d minus j copies
are real roots. The total degree in the two draws is at most d. -/
theorem honest (v : Grid d → F) (inj : Function.Injective v) (a c : F) (i : Grid d) :
    digit v a (v i)=term d a i ∧ (digit v a c).totalDegree≤d := by
  constructor
  · rw [digit,sum_eq_single i]
    · simp [(weights v inj i).2.1]
    · intro j _ ne
      simp [(weights v inj j).2.1,ne]
    · simp
  · unfold digit
    refine (totalDegree_finset_sum ..).trans (Finset.sup_le fun j _ => ?_)
    refine (totalDegree_mul ..).trans ?_
    rw [totalDegree_C,zero_add]
    unfold term
    have h : ((X 0-C a : Bi F)).totalDegree≤1 :=
      (totalDegree_sub ..).trans (by simp)
    refine (totalDegree_mul ..).trans ?_
    have a1 := (totalDegree_pow (X 0-C a : Bi F) (d-j.val)).trans
      (Nat.mul_le_mul_left _ h)
    have b1 := totalDegree_pow (X 1 : Bi F) j.val
    simp only [totalDegree_X,mul_one] at a1 b1
    have := j.isLt
    omega

open Polynomial

def liftY (F : Type*) [Field F] : Bi F →+* Polynomial (Polynomial F) :=
  MvPolynomial.eval₂Hom (C.comp C) (fun i => if i=0 then C X else X)

/--
id: F2454
from: [I0352, F2441, F2452, E02625]
keywords: [dummy power, polynomial ring, radix coefficient, multiplicity]

As a polynomial in the dummy factor Y, the coefficient of Y^j
is the interpolation weight times a power of the real factor. -/
theorem coeff (v : Grid d → F) (a c : F) (i : Grid d) :
    (liftY F (digit v a c)).coeff i.val =
      C (weight v c i)*(X-C a)^(d-i.val) := by
  have t (j : Grid d) : liftY F (MvPolynomial.C (weight v c j)*term d a j) =
      C (C (weight v c j)*(X-C a)^(d-j.val))*X^j.val := by
    simp [liftY,term,mul_assoc]
  rw [digit,map_sum,finset_sum_coeff,sum_eq_single i]
  · rw [t,coeff_C_mul_X_pow,if_pos rfl]
  · intro j _ ne
    rw [t,coeff_C_mul_X_pow,if_neg (fun e => ne (Fin.ext e.symm))]
  · simp

/--
id: F2455
from: [I0352, E02625]
keywords: [monomial divisor, trailing degree, integral domain, polynomial width]

A divisor of a nonzero monomial with nonzero constant term
has degree zero over any integral domain. -/
theorem divides {R : Type*} [CommRing R] [IsDomain R]
    {p : R[X]} (h : p.coeff 0≠0) {a : R} (ha : a≠0) {t : ℕ}
    (e : p ∣ C a*X^t) : p.natDegree=0 := by
  obtain ⟨q,e⟩ := e
  have ne : p*q≠0 := by rw [← e]; exact mul_ne_zero (C_ne_zero.mpr ha) (pow_ne_zero _ X_ne_zero)
  obtain ⟨u,v⟩ := mul_ne_zero_iff.mp ne
  have one := congrArg natDegree e
  rw [natDegree_C_mul_X_pow _ _ ha,natDegree_mul u v] at one
  have two := congrArg natTrailingDegree e
  rw [natTrailingDegree_mul (C_ne_zero.mpr ha) (pow_ne_zero _ X_ne_zero),
    natTrailingDegree_C,natTrailingDegree_X_pow,natTrailingDegree_mul u v,
    natTrailingDegree_eq_zero.mpr (.inr h)] at two
  have := natTrailingDegree_le_natDegree q
  omega

/--
id: F2456
from: [I0352, F2452, F2454, F2455, E02625]
keywords: [automatic digit range, homogeneous interpolation, arbitrary radix, monomial target]

Every submitted factor dividing the required monomial is
on the allowed code grid. No integer lift is needed. -/
theorem recover (pos : 0<d) (v : Grid d → F) (inj : Function.Injective v) (a c : F)
    (p : F[X]) (ne : p≠0) (t : ℕ)
    (div : liftY F (digit v a c) ∣ C p*X^t) : ∃ i, c=v i := by
  by_contra! off
  have nz (i : Grid d) : (liftY F (digit v a c)).coeff i.val≠0 := by
    rw [coeff]
    exact mul_ne_zero (C_ne_zero.mpr ((weights v inj i).2.2 c off))
      (pow_ne_zero _ (X_sub_C_ne_zero a))
  have zero := divides (nz ⟨0,by omega⟩) ne div
  exact nz ⟨d,by omega⟩ (coeff_eq_zero_of_natDegree_lt (zero ▸ pos))

end
end Akita.DummyRadix
