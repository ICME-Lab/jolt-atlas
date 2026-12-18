import Akita.Q4Sheet

/-! I0792. Every quantity used at the first range challenge is
defined even if the header, inverse, ranges or jumps are invalid. -/
namespace Akita.Q4Choice
open Q4Field Q4Sheet Q4Direction Q4Digits
open RegisteredRow (Point)
open scoped Q4Field
noncomputable section

structure Reveal where
  p : Point
  norm : ℤ
  cross : ℤ
  improve : ℤ
  jump : Row
  slot : Fin 2048

def Accepted (s : ℕ) (r : Reveal) :=
  (∀ i, |r.jump i|≤2) ∧
  0≤r.norm ∧ r.norm≤cap s ∧ |r.cross|<2^61 ∧ |r.improve|<2^54 ∧
  r.p.d^2*(r.norm-radius s)+2*r.p.d*r.cross+PrivateBand.E≤0 ∧
  (r.p.a=0 ∨ 0<2*r.p.a*(r.p.d*r.norm+r.cross)-r.p.a^2*(r.norm+radius s)+
    PrivateBand.E+r.p.a*r.improve)

abbrev Mode := Option Reveal
def allowed (s : ℕ) : Mode → Prop
  | none => True
  | some r => Accepted s r

def coef (p : Point) := if p.k≤20 then (1:ℤ) else 2^(p.k-20)*p.c
def scale (p : Point) := if p.k≤20 then max p.c 1 else (1:ℤ)
def width (p : Point) :=
  if p.k≤20 then p.m else WideLow.width (2^(p.k-20)) p.c

def e : Mode → ℤ | none => 1 | some _ => 0
def alpha : Mode → ℤ | none => 1 | some r => coef r.p
def fixed : Mode → ℤ | none => 0 | some r => scale r.p
def extra : Mode → ℤ | none => 0 | some r => width r.p
def out : Mode → ℤ | none => 0 | some r => r.p.d
def prev : Mode → ℤ | none => 0 | some r => r.p.a
def jump : Mode → Row | none => 0 | some r => r.jump
def postedN : Mode → ℤ | none => 0 | some r => r.norm
def postedC : Mode → ℤ | none => 0 | some r => r.cross
def postedJ : Mode → ℤ | none => 0 | some r => r.improve

variable (u : Fields) (m : Mode)
def stride := Q4Band.mix u.a Q4Band.band
def step := stride u-e m
def idx := u.j+e m
def beta := fixed m+idx u m
def limit := stride u+extra m
def D := u.d+out m
def cut := u.d-step u m
def floor : Base :=
  Q4Band.half*((u.d-idx u m:ℤ):Base)+u.q+((out m/2:ℤ):Base)
def upper := PrivateBand.M*u.h+u.l
def lower := PrivateBand.M*u.h'+u.l'
def size (s : ℕ) := e m*cap s-u.slack
def cross (s : ℕ) : Base :=
  Q4Band.half*((u.d*(e m*radius s-size u m s)-upper u-u.v:ℤ):Base)
def claimN (s : ℕ) : Base := (size u m s:Base)+postedN m
def claimC (s : ℕ) : Base := cross u m s+postedC m
def virtual (X : Base) (h C : ℤ) :=
  (u.inv:Base)*(X-((D u m*h:ℤ):Base)+floor u m-((alpha m*C:ℤ):Base))

structure Tests (s : ℕ) (a : Short u) : Prop where
  basic : Q4Band.Conditions (header a) (e m)
  inverse : (u.inv:Base)*(beta u m:Base)=1
  high : ((u.d*u.h+u.y:ℤ):Base)=((e m*(PrivateBand.E/PrivateBand.M):ℤ):Base)
  low : ((u.d*u.l:ℤ):Base)=((PrivateBand.M*u.y+u.r:ℤ):Base)
  high' : ((cut u m*u.h'+u.y':ℤ):Base)=((e m*(PrivateBand.E/PrivateBand.M):ℤ):Base)
  low' : ((PrivateBand.M*u.y':ℤ):Base)=((cut u m*u.l'+u.r'+e m:ℤ):Base)
  both : ((u.v+u.w:ℤ):Base)=((step u m*(size u m s+e m*radius s)+lower u-upper u:ℤ):Base)
  inactive : e m=0 → ((u.j+u.q+u.slack+u.v+u.w+u.h+u.l+u.h'+u.l':ℤ):Base)=0

def Scale (p : Point) :=
  D u m=p.d ∧ floor u m=((p.d/2:ℤ):Base) ∧ beta u m=scale p ∧
  alpha m=coef p ∧ limit u m=width p

variable {u m} {s : ℕ} {a : Short u}

/--
id: F6112
from: [I0792, F5848, F6110]
keywords: [hidden scale, moment equations, matched divisor, floor, ordinary width]

In the hidden branch no upper bank is active. The denominator
and predecessor are the recovered interior grid neighbors.
-/
theorem regular (t : Tests u none s a) :
    ∃ p, Scale u none p ∧ Q4Band.Regular p ∧ step u none=p.m-1 ∧ cut u none=p.a := by
  obtain ⟨p,reg,mb,j,d,f⟩ := Q4Band.regular (header a) t.basic
  have k := reg.2.1
  change stride u=p.m at mb
  change u.j+1=p.c at j
  change u.d=p.d at d
  change Q4Band.half*((u.d-(u.j+1):ℤ):Base)+u.q=((p.d/2:ℤ):Base) at f
  have c : max p.c 1=p.c := max_eq_left (by have := a.j; unfold SharedDivisor.low at this; omega)
  refine ⟨p,?_,reg,by rw [step,mb]; rfl,?_⟩
  · simp only [Scale,D,out,add_zero,d,floor,idx,e,Int.zero_ediv,Int.cast_zero,
      beta,fixed,zero_add,scale,if_pos k,c,j,alpha,coef,limit,extra,mb,width]
    rw [d,j] at f
    exact ⟨trivial,f,trivial,trivial,trivial⟩
  · rw [cut,step,d,mb,reg.2.2.2]
    rfl

/--
id: F6113
from: [I0792, F5849, F6110]
keywords: [public fallback, inactive private row, base band, public moments]

The private fields have no residual effect on the divisor, width,
floor or two reported moments at any fallback position.
-/
theorem fallback {r : Reveal} (t : Tests u (some r) s a) :
    Scale u (some r) r.p ∧ claimN u (some r) s=(r.norm:Base) ∧
      claimC u (some r) s=(r.cross:Base) := by
  obtain ⟨ms,j,q,d,h,v,_,x,y,_,_⟩ := Q4Band.inactive (header a)
    u.slack u.v u.w u.h u.l u.h' u.l' t.basic a.slack a.v a.w
    ⟨a.first.1,a.first.2.1,a.second.1,a.second.2.1⟩ (t.inactive rfl)
  change stride u=0 at ms
  change u.j=0 at j
  change u.q=0 at q
  change u.d=0 at d
  simp [Scale,D,floor,beta,idx,alpha,limit,claimN,claimC,cross,size,upper,postedC,postedN,
    e,extra,out,fixed,ms,j,q,d,h,v,x,y]

/--
id: F6114
from: [I0792, F5482, F6112, F6113, E05586]
keywords: [field inverse, wide word, deterministic residual, direction]

Once the inverse test holds the early virtual expression is
exactly the missing residue, for either bank configuration.
-/
theorem residue (t : Tests u m s a) (X : Base) (h C : ℤ) :
    X=((D u m*h:ℤ):Base)+((alpha m*C:ℤ):Base)+(beta u m:Base)*virtual u m X h C-
      floor u m := by
  rw [virtual,← mul_assoc,mul_comm (beta u m:Base),t.inverse]
  ring

end
end Akita.Q4Choice
