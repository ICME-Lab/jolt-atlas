import Akita.MirrorScore

/-! I0710. Necessary algebra of a one-product projection.
All identities concern the homogeneous quadratic part. -/
namespace Akita.ScoreCone
variable {R : Type*} [CommRing R]

def form (a b m y h k : R) := a*h*(2*y-h)+b*k*(2*y-k)+m*h^2

def factors (a b m : R) :=
  ∃ r s t u v w : R, ∀ y h k : R,
    form a b m y h k=(r*y+s*h+t*k)*(u*y+v*h+w*k)

def plus (a m : R) := a-m
def minus (a b m : R) := -b-a-m

/--
id: F5221
from: [I0709, I0710, F5205, E05054]
keywords: [linear factors, parallel lines, constant restriction, rank constraint]

A product with no quadratic variation along a direction, but
nonconstant on one line, vanishes on every constant parallel line.
-/
theorem flat [IsDomain R] (r u s t x y : R) (top : r*u=0)
    (change : (r+s)*(u+t)≠s*t) (same : (r+x)*(u+y)=x*y) : x*y=0 := by
  rcases mul_eq_zero.mp top with hr|hu
  · have nz : u≠0 := by intro e; simp [e,hr] at change
    have h : x*u=0 := by rw [hr,zero_add,mul_add] at same; simpa using same
    rw [(mul_eq_zero.mp h).resolve_right nz,zero_mul]
  · have nz : r≠0 := by intro e; simp [e,hu] at change
    have h : r*y=0 := by rw [hu,zero_add,add_mul] at same; simpa using same
    rw [(mul_eq_zero.mp h).resolve_left nz,mul_zero]

/--
id: F5222
from: [I0709, I0710, F5205, F5221, E05054]
keywords: [coefficient condition, homogeneous quadratic, one product, common reference]

The line through (h,k)=(b,−a) is constant in y. The line
through (0,1) is nonconstant as soon as 2b is nonzero.
-/
theorem necessary [IsDomain R] (a b m : R) (two : (2:R)≠0) (hb : b≠0)
    (ok : factors a b m) : b*(m-a)=a^2 := by
  obtain ⟨r,s,t,u,v,w,eq⟩ := ok
  have top : r*u=0 := by simpa [form] using (eq 1 0 0).symm
  have change : (r+t)*(u+w)≠t*w := by
    have a1 := eq 1 0 1
    have a0 := eq 0 0 1
    simp only [mul_zero,add_zero,zero_add,mul_one] at a1 a0
    intro same
    rw [same,← a0] at a1
    apply mul_ne_zero two hb
    unfold form at a1
    linear_combination a1
  have line : form a b m 1 b (-a)=form a b m 0 b (-a) := by unfold form; ring
  have same : (r+(s*b+t*(-a)))*(u+(v*b+w*(-a)))=(s*b+t*(-a))*(v*b+w*(-a)) := by
    rw [eq,eq] at line
    simpa only [mul_zero,zero_add,mul_one,add_assoc] using line
  have h := flat _ _ _ _ _ _ top change same
  have z := eq 0 b (-a)
  simp only [mul_zero,zero_add,h] at z
  apply sub_eq_zero.mp
  apply mul_left_cancel₀ hb
  rw [mul_zero]
  unfold form at z
  linear_combination z

/--
id: F5223
from: [I0709, I0710, F5201, F5222, E05053, E05054]
keywords: [reflected product, two endpoints, square divisor, coefficient identity]

The two translated coefficients always multiply to the common square.
-/
theorem square [IsDomain R] (a b m : R) (two : (2:R)≠0) (hb : b≠0)
    (ok : factors a b m) : plus a m*minus a b m=m^2 := by
  unfold plus minus
  linear_combination necessary a b m two hb ok

/--
id: F5224
from: [I0709, I0710, F5205, F5223, E05052]
keywords: [three factors, one product, reflected pair, unused variables]

A common multiplier C allows a variable to be neither positive
nor negative. The multiplier is applied to just one operand.
-/
theorem produce (A B C : R) :
    factors (C*A*(A+B)) (-C*(A+B)^2) (C*A*B) ∧
    plus (C*A*(A+B)) (C*A*B)=C*A^2 ∧
    minus (C*A*(A+B)) (-C*(A+B)^2) (C*A*B)=C*B^2 := by
  refine ⟨⟨0,C*A,-C*(A+B),2*(A+B),-A,-(A+B),fun y h k => ?_⟩,?_,?_⟩
  · unfold form
    ring
  · unfold plus
    ring
  · unfold minus
    ring

end Akita.ScoreCone
