import Akita.SignedCount
import Mathlib.RingTheory.Polynomial.UniqueFactorization
import Mathlib.Algebra.MvPolynomial.NoZeroDivisors

/-! I0710. Removing one copy of the common prime from the centre
leaves three possible allocations on the ends. -/
namespace Akita.SquareSplit
open MvPolynomial

/--
id: F5230
from: [I0710, F5223, E05055]
keywords: [reflected divisors, square product, prime allocation, repeated factor]

Removing a prime from the centre consumes two copies distributed
between the two endpoints. No coprimality of the endpoints is needed.
-/
theorem extract {R : Type*} [CommRing R] [IsDomain R] (p m u v : R) (hp : Prime p)
    (sq : u*v=(p*m)^2) :
    ∃ (b : Fin 3) (x y : R), u=p^b.val*x ∧ v=p^(2-b.val)*y ∧ x*y=m^2 := by
  have d : p ∣ u*v := ⟨p*m^2,by rw [sq]; ring⟩
  by_cases h : p ∣ u
  · obtain ⟨x,hx⟩ := h
    have e : x*v=p*m^2 := by
      apply mul_left_cancel₀ hp.ne_zero
      rw [← mul_assoc,← hx,sq]
      ring
    rcases hp.dvd_or_dvd (show p ∣ x*v from ⟨_,e⟩) with t|t
    · obtain ⟨y,hy⟩ := t
      refine ⟨2,y,v,by rw [hx,hy]; norm_num; ring,by simp,?_⟩
      apply mul_left_cancel₀ hp.ne_zero
      rw [← mul_assoc,← hy,e]
    · obtain ⟨y,hy⟩ := t
      refine ⟨1,x,y,by simpa using hx,by simpa using hy,?_⟩
      apply mul_left_cancel₀ hp.ne_zero
      rw [mul_left_comm,← hy,e]
  · obtain ⟨x,hx⟩ := (hp.dvd_or_dvd d).resolve_left h
    have e : u*x=p*m^2 := by
      apply mul_left_cancel₀ hp.ne_zero
      rw [mul_left_comm,← hx,sq]
      ring
    obtain ⟨y,hy⟩ := (hp.dvd_or_dvd (show p ∣ u*x from ⟨_,e⟩)).resolve_left h
    refine ⟨0,u,y,by simp,by rw [hx,hy]; norm_num; ring,?_⟩
    apply mul_left_cancel₀ hp.ne_zero
    rw [mul_left_comm,← hy,e]

variable {F σ : Type*} [Field F]

/--
id: F5231
from: [I0282, I0710, F1918, F5230, E05055]
keywords: [nonconstant prime, total degree, multivariate polynomial, degree loss]

Every extracted prime consumes at least one unit of total degree.
-/
theorem cost (p x : MvPolynomial σ F) (hp : Prime p) (hx : x≠0) (b : ℕ) :
    x.totalDegree+b≤(p^b*x).totalDegree := by
  have pos : 0<p.totalDegree := by
    by_contra! h
    have e := totalDegree_eq_zero_iff_eq_C.mp (Nat.eq_zero_of_le_zero h)
    have c : p.coeff 0≠0 := by
      intro t
      exact hp.ne_zero (by rw [e,t,map_zero])
    exact hp.not_unit (e.symm ▸ (isUnit_iff_ne_zero.mpr c).map C)
  induction b with
  | zero => simp
  | succ b ih =>
    rw [pow_succ',mul_assoc,totalDegree_mul_of_isDomain hp.ne_zero
      (mul_ne_zero (pow_ne_zero _ hp.ne_zero) hx)]
    omega

/--
id: F5232
from: [I0710, F5230, F5231, E05055]
keywords: [two degree budgets, signed capacity shift, complementary quotient]

The shifted budget only needs the allocation, independently of the
prime's degree or its remaining multiplicity.
-/
theorem step (p m u v : MvPolynomial σ F) (hp : Prime p) (hm : m≠0)
    (sq : u*v=(p*m)^2) (d : ℕ) (j : ℤ)
    (hu : (u.totalDegree:ℤ)≤d+1+j) (hv : (v.totalDegree:ℤ)≤d+1-j) :
    ∃ (b : Fin 3) (x y : MvPolynomial σ F), u=p^b.val*x ∧ x*y=m^2 ∧
      (x.totalDegree:ℤ)≤d+(j+1-b.val) ∧ (y.totalDegree:ℤ)≤d-(j+1-b.val) := by
  obtain ⟨b,x,y,hx,hy,e⟩ := extract p m u v hp sq
  have nz : x*y≠0 := by rw [e]; exact pow_ne_zero _ hm
  have a := cost p x hp (left_ne_zero_of_mul nz) b.val
  have c := cost p y hp (right_ne_zero_of_mul nz) (2-b.val)
  rw [← hx] at a
  rw [← hy] at c
  exact ⟨b,x,y,hx,e,by omega,by omega⟩

end Akita.SquareSplit
