import Akita.Q4Bank

/-! I0792. The 24 equations used by the cubic reader, evaluated
in the extension, without assuming a well formed integer row. -/
namespace Akita.Q4Clauses
open Q4Field Q4Sheet Q4Choice Q4Direction Finset
open scoped Q4Field
noncomputable section

structure Data where
  a : Fin 13 → E
  j : E
  gap : E
  q : E
  d : E
  inv : E
  slack : E
  v : E
  w : E
  h : E
  l : E
  y : E
  r : E
  h1 : E
  l1 : E
  y1 : E
  r1 : E
  regular : E
  fixed : E
  target : E
  cap : E
  live : E

def pack (s : ℕ) (u : Fields) (m : Mode) : Data :=
  ⟨fun i => u.a i,u.j,u.gap,u.q,u.d,u.inv,u.slack,u.v,u.w,
    u.h,u.l,u.y,u.r,u.h',u.l',u.y',u.r',
    e m,fixed m,(e m*radius s:ℤ),(e m*cap s:ℤ),1⟩

variable (r : Data)
def total := ∑ i, r.a i
def M := ∑ i, r.a i*(Q4Band.band i:E)
def F := ∑ i, r.a i*(RadiusLadder.initial (Q4Band.band i):E)
def step := M r-r.regular
def C := r.j+r.regular
def bit := C r-2*r.q
def pre := r.d-step r
def N := r.cap-r.slack
def U := r.h*16777216+r.l
def L := r.h1*16777216+r.l1
def Z := r.j+r.q+r.slack+r.v+r.w+r.h+r.l+r.h1+r.l1
def eps : E := ((PrivateBand.E/PrivateBand.M:ℤ):E)
def tests : Fin 11 → E :=
  ![total r-r.regular,r.j-F r-r.gap,r.d-r.regular*65536-C r*step r,
    bit r*(bit r-1),r.inv*(r.fixed+C r)-r.live,r.d*r.h+r.y-r.regular*eps,
    r.d*r.l-r.y*16777216-r.r,pre r*r.h1+r.y1-r.regular*eps,
    r.y1*16777216-pre r*r.l1-r.r1-r.regular,
    r.v+r.w-step r*(N r+r.target)-L r+U r,(1-r.regular)*Z r]
def vec : Fin 24 → E := Fin.append (fun i : Fin 13 => r.a i*(r.a i-1)) (tests r)
def cross := inc Q4Band.half*(r.d*(r.target-N r)-U r-r.v)
def floor := inc Q4Band.half*(r.d-C r)+r.q

variable (s : ℕ) (u : Fields) (m : Mode)

/--
id: F6123
from: [I0792, F3509, F5848]
keywords: [first stride, ceiling, integer quotient, band selection]

The first-stride constant in the polynomial agrees with the
registered trimmed grid at every allowed exponent.
-/
theorem first (i : Fin 13) :
    let w := Q4Band.band i
    1+(w*65536/2-65536+w-2)/(w-1)=RadiusLadder.initial w := by
  dsimp only [RadiusLadder.initial,RadiusLadder.up]
  rw [show Q4Band.band i*65536/2-65536+Q4Band.band i-2=
    32768*Q4Band.band i-65536+(Q4Band.band i-1)-1 by omega,add_comm]

/--
id: F6124
from: [I0792, F5917, F6112, F6113]
keywords: [unverified header, integer embedding, selector, stride, actual inputs]

The projected header terms before checking the supplied bits.
-/
theorem selectors :
    total (pack s u m)=((∑ i, u.a i:ℤ):E) ∧
    M (pack s u m)=(stride u:E) ∧ F (pack s u m)=(Q4Band.first u.a:E) := by
  simp only [total,M,F,pack,stride,Q4Band.first,Q4Band.mix,Int.cast_sum,Int.cast_mul,
    Function.comp_apply,and_self]

/--
id: F6125
from: [I0792, F6124, F6114]
keywords: [row data, branch mask, energy cap, arbitrary row, public shift]

These coefficients in the polynomial give the desired casts
even if neither branch of the readout is known to be valid yet.
-/
theorem clauses :
    step (pack s u m)=(Q4Choice.step u m:E) ∧
    C (pack s u m)=(Q4Choice.idx u m:E) ∧
    bit (pack s u m)=((Q4Choice.idx u m-2*u.q:ℤ):E) ∧
    pre (pack s u m)=(cut u m:E) ∧
    N (pack s u m)=(Q4Choice.size u m s:E) ∧
    U (pack s u m)=(upper u:E) ∧ L (pack s u m)=(lower u:E) := by
  simp only [pre,step,bit,(selectors s u m).2.1,C,N,U,L]
  simp only [pack,Q4Choice.step,
    Q4Choice.idx,cut,Q4Choice.size,upper,lower,Int.cast_add,Int.cast_mul,Int.cast_ofNat,
    Int.cast_sub]
  norm_num [PrivateBand.M,mul_comm]

/--
id: F6126
from: [I0792, F6125, F5917]
keywords: [hidden norm, scale correction, signed cross, unconditional evaluation]

The cubic formula uses these two expressions even on a rejected
path. Keep the half of the public scale independent of the private floor.
-/
theorem adjusted :
    cross (pack s u m)=inc (Q4Choice.cross u m s) ∧
    floor (pack s u m)+((out m/2:ℤ):E)=inc (Q4Choice.floor u m) := by
  obtain ⟨_,c,_,_,n,h,_⟩ := clauses s u m
  simp only [cross,floor,n,h,c]
  simp only [Q4Choice.cross,Q4Choice.floor,map_mul,map_add,map_sub,map_intCast,pack,
    Int.cast_sub,Int.cast_mul,and_self]

/--
id: F6127
from: [I0792, F5846, F6124]
keywords: [24 equations, selector bits, remaining eleven, vector extraction]

The first 13 checks are Boolean tests. Their sum and the
complementary ranges already suffice for the selector argument.
-/
theorem endTests (h : ∀ i, vec r i=0) : ∀ i, tests r i=0 := by
  intro i
  simpa only [vec,Fin.append_right] using h (Fin.natAdd 13 i)

end
end Akita.Q4Clauses
