import Akita.Q4Prior

/-! I0792. An unconditional form of the implicit product. In
particular the factors use no inverse of a trace-dependent word. -/
namespace Akita.Q4Pairing
open Q4Field Q4Bank Q4Choice Q4Sheet Q4Raw Q4Prefix Finset RowCheck
open Q4State (Candidate)
open scoped Q4Field
noncomputable section

structure Prices where
  time : Q4Packing.Pos → E
  first : Stage → Channel → E
  below : Stage → Channel → E

abbrev Seed := Q4Cubic.Point × E × E × E
def z (c : Seed) := c.2.1
def mixB (c : Seed) := c.2.2.1
def mixG (c : Seed) := c.2.2.2

variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Prices) (c : Seed) (p : Probe)
  (u : Place) (i : Channel)

def b := mixB c*eqWeight c.1 (Q4Stage.position u)
def g := mixG c*eqWeight c.1 (Q4Stage.position u)
def axis := p.level u.1.val*p.time u.2
def high := r.first u.1 i+r.below u.1 i
def w := r.time u.2*high r u i
def left := inc (X a u i)+(z c-(D (fields a u) (d u):E))*(H a u i:E)
def right := w r u i*((fields a u).inv:E)+b c u*H a u i+2*g c u*jump (d u) i
def read := axis p u*p.coord i
def correction := read p u i*((D (fields a u) (d u):E)-z c)*H a u i
def fee :=
  r.time u.2*(r.first u.1 i*inc (Q4Prior.value a d u i)+
    r.below u.1 i*inc (Q4Prior.other a d u i))
def energy := (H a u i:E)^2
def signed := (H a u i:E)*(inc (X a u i)-(D (fields a u) (d u):E)*H a u i)
def adjust :=
  2*(jump (d u) i:E)*(inc (X a u i)-(prev (d u):E)*H a u i)-
    (prev (d u):E)*(jump (d u) i:E)^2-
    2*((fields a u).d:E)*((jump (d u) i:E)*H a u i)
def pay (rho : E) :=
  g c u*((prev (d u):E)*(jump (d u) i:E)^2-
    2*jump (d u) i*((out (d u):E)-prev (d u)-z c)*H a u i)-
  rho*read p u i*(2*g c u*jump (d u) i)+
  w r u i*alpha (d u)*Q4Bank.ext a.x (d u) i
def share (rho eta : E) :=
  r.time u.2*r.below u.1 i*((limit (fields a u) (d u):E)-1048576)+
  ((fields a u).inv:E)*(w r u i*(z c*H a u i+(alpha (d u):E)*lo a.x u i-
    inc (floor (fields a u) (d u)))-rho*read p u i*w r u i)-
  read p u i*(rho*b c u+eta*((D (fields a u) (d u):E)-z c))*H a u i

/--
id: F6154
from: [I0792, F5482, F6150, F6151, E05595]
keywords: [unverified inverse, sparse correction, adjusted improvement, virtual digit]

This identity holds for every choice of posted inverse, hidden
and public divisors, predecessor, floor, and both limbs. The
two deferred terms use the same point and different scalars.
-/
theorem identity {F : Type} [CommRing F]
    (x h j l s d o a m v f q u t y i b g z rho eta : F) :
    let w := t*(u+y)
    let L := x+(z-(d+o))*h
    let R := w*v+b*h+2*g*j
    let V := v*(x-(d+o)*h+f-m*l)-m*s
    t*y*(q-1048576)+v*(w*(z*h+m*l-f)-rho*i*w)-i*(rho*b+eta*(d+o-z))*h+
      (g*(a*j^2-2*j*(o-a-z)*h)-rho*i*(2*g*j)+w*m*s)=
      L*R-t*(u*V+y*(V+1048576-q))-b*(h*(x-(d+o)*h)+z*h^2)-
      g*(2*j*(x-a*h)-a*j^2-2*d*(j*h))-rho*(i*R)-eta*(i*(d+o-z)*h) := by
  dsimp only
  ring

/--
id: F6155
from: [I0792, F5917, F6154, F6152]
keywords: [implicit product, high and guard, physical row, full contraction]

No separation of either factor, nor any successful range test, is
necessary to expand the three genuine statistic coefficients.
-/
theorem cell (rho eta : E) :
    share a d r c p u i rho eta+pay a d r c p u i rho=
      left a d c u i*right a d r c u i-fee a d r u i-
      b c u*(signed a d u i+z c*energy a u i)-g c u*adjust a d u i-
      rho*(read p u i*right a d r c u i)-eta*correction a d c p u i := by
  simp only [share,pay,left,right,fee,signed,energy,adjust,correction,w,high,
    Q4Prior.other,Q4Prior.value,virtual,D,Int.cast_add,Int.cast_mul,
    map_add,map_sub,map_mul,map_intCast,map_ofNat]
  exact identity _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/--
id: F6156
from: [I0792, F6151, F6155, F6118]
keywords: [cross, energy, sparse correction, base arithmetic, linear sums]

The effective improvement uses the hidden d also on attempted
public rows. Its effect disappears after the mask is enforced.
-/
theorem sums :
    (∑ i, signed a d u i)=inc (Q4Direction.C (X a u) (H a u) (D (fields a u) (d u))) ∧
    (∑ i, energy a u i)=inc (SquaredRadius.energy (H a u):Base) ∧
    (∑ i, adjust a d u i)=inc (Q4Prior.change (fields a u) (d u) (X a u) (H a u)) := by
  simp only [signed,energy,adjust,Q4Direction.C,Q4Prior.change,Q4Local.improvement,
    SquaredRadius.energy,Int.cast_sum,Int.cast_pow,map_sum,map_pow,map_sub,map_mul,
    map_intCast,map_ofNat,sum_sub_distrib,mul_sum,mul_assoc,and_self]

end
end Akita.Q4Pairing
