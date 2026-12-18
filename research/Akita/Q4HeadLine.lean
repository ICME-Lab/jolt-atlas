import Akita.Q4Vote
import Akita.RotaryMixed

/-! I0791. The twelve HEAD fields and the three virtual low words. -/
namespace Akita.Q4HeadLine
open Q4Field SharedDivisor Q4Early
open scoped Q4Field
noncomputable section

abbrev Line := Fin 12 → ℤ
variable (f : Line)
def A := f 0+65536*f 1
def C := f 2+65536*f 3
def H : Base := (A f:Base)+C f
def b : Base := f 6
def r : Base := f 7
def q : Base := f 8
def V : Base := f 9
def s : Base := f 10
def z : Base := f 11
def d := 64*H f+r f
def c := 2*b f+1-s f
def limbs : Fin 3 → Base :=
  ![128*H f-((q f+1-s f)*65535+2*(1-s f))-65536*f 4,
    (q f+1)*65535+1-s f-64*H f-65536*f 5,2*q f-1+s f-r f]
def tests (S : ℤ) : Fin 7 → Base :=
  ![H f^2+4*A f-128*S-17180,(q f+1)*V f-32768,s f*(s f-1),
    s f*q f,s f*b f,z f-64*s f*H f,d f-65536*(1-s f)-z f-q f*c f]

/--
id: F6077
from: [I0791, F4219, E05580]
keywords: [three low limbs, head row, signed coefficients, real slots]

All constants and the two high-slot signs in the range transpose.
-/
theorem expand (i j k : Base) :
    i*limbs f 0+j*limbs f 1+k*limbs f 2=
    (128*i-64*j)*H f+(65535*(j-i)+2*k)*q f+(65537*i-j+k)*s f-
    k*r f-65536*(i*f 4+j*f 5)-65537*i+65536*j-k :=
  HeadFold.limbs i j k (H f) (q f) (s f) (r f) (f 4) (f 5)

/--
id: F6078
from: [I0791, F4211, F6077]
keywords: [high slot, virtual words, head range, shared divisors]

The head needs three further word memberships. Their high
limbs are the physical words four and five. They are not selected
after the hidden root has been decoded.
-/
theorem assemble (h : ∀ i, low 65536 (f i))
    (l : ∀ i, Lift 65536 (limbs f i)) :
    ∃ L U w : ℤ, low (2^32) (A f) ∧ low (2^32) (C f) ∧
      low (2^32) L ∧ low (2^32) U ∧ low 65536 w ∧
      128*H f-((q f+1-s f)*65535+2*(1-s f))=L ∧
      (q f+1)*65535+1-s f-64*H f=U ∧ 2*q f-1+s f-r f=w := by
  obtain ⟨x,hx,ex⟩ := l 0
  obtain ⟨y,hy,ey⟩ := l 1
  obtain ⟨w,hw,ew⟩ := l 2
  have pair {u v : ℤ} (a : low 65536 u) (b : low 65536 v) :
      low (2^32) (u+65536*v) := by unfold low at *; omega
  refine ⟨x+65536*f 4,y+65536*f 5,w,pair (h 0) (h 1),pair (h 2) (h 3),
    pair hx (h 4),pair hy (h 5),hw,?_,?_,ew.symm⟩
  · rw [Int.cast_add,Int.cast_mul,Int.cast_ofNat,ex]
    exact (sub_add_cancel _ _).symm
  · rw [Int.cast_add,Int.cast_mul,Int.cast_ofNat,ey]
    exact (sub_add_cancel _ _).symm

/--
id: F6079
from: [I0791, F4211, F6078, F4496]
keywords: [seven checks, head normalization, field equations, restoration, hidden power]

For an arbitrary integer energy, all clauses of the dyadic
certificate follow from exactly these short words and seven tests.
The later integer lift separately uses the upper bound on energy.
-/
theorem certificate (S : ℤ) (h : ∀ i, low 65536 (f i))
    (l : ∀ i, Lift 65536 (limbs f i)) (e : ∀ i, tests f S i=0) :
    ∃ L U w, DyadicHead.certificate S (A f) (C f) L U (f 8) (f 9) (f 6) (f 7) w
      (s f) (z f) := by
  obtain ⟨L,U,w,ha,hc,hl,hu,hw,el,eu,ew⟩ := assemble f h l
  refine ⟨L,U,w,ha,hc,hl,hu,h 6,h 7,hw,h 8,h 9,e 2,e 3,e 4,?_,el,eu,ew,?_,
    sub_eq_zero.mp (e 5),?_⟩
  · simp only [Int.cast_mul,Int.cast_add,Int.cast_one,Int.cast_ofNat]
    exact sub_eq_zero.mp (e 1)
  · have a : H f^2+4*A f-128*S-17180=0 := e 0
    simp only [Int.cast_add,Int.cast_pow,Int.cast_mul,Int.cast_ofNat]
    unfold H at a
    linear_combination a
  · have a : d f-65536*(1-s f)-z f-q f*c f=0 := e 6
    unfold d H r q c b at a
    linear_combination a

end
end Akita.Q4HeadLine
