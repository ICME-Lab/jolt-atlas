import Akita.Q4Band

/-! I0781. From both branches of the row test to a total reference
function on integer vectors. An accepted row never uses its default. -/
namespace Akita.Q4Direction
open Finset Q4Digits SquaredRadius PrivateBand
open RegisteredRow (Point grid)
open SharedDivisor (low)
noncomputable section

abbrev Big : ℤ := 2684354560
abbrev Small : ℤ := 167772160
def radius (s : ℕ) : ℤ := if s%2=0 then Big else Small
def cap (s : ℕ) : ℤ := if s%2=0 then 2686977279 else 168428799

def First (x : Row) (s : ℕ) (p : Point) :=
  level x E (radius s) p.d≤0 ∧ ∀ t : Point, t.d<p.d → 0<level x E (radius s) t.d

open Classical in
def direction (s : ℕ) (x : Row) : Row :=
  if h : ∃ p, First x s p then SquaredRadius.round x (choose h).d else 0

def Signed (X : Fin 2560 → Z) (x : Row) :=
  ∀ i, |x i|<2^57 ∧ (x i:Z)=X i

def C (X : Fin 2560 → Z) (h : Row) (d : ℤ) : Z :=
  ∑ i, (h i:Z)*(X i-(d:Z)*h i)

def Public (s : ℕ) (p : Point) (X : Fin 2560 → Z) (h : Row) :=
  ∃ (j : Row) (n c z : ℤ), (∀ i, |j i|≤2) ∧
    0≤n ∧ n≤cap s ∧ |c|<2^61 ∧ |z|<2^54 ∧
    (energy h:Z)=n ∧ C X h p.d=c ∧
    2*(∑ i, (j i:Z)*(X i-(p.a:Z)*h i))-(p.a:Z)*energy j=z ∧
    p.d^2*(n-radius s)+2*p.d*c+E≤0 ∧
    (p.a=0 ∨ 0<2*p.a*(p.d*n+c)-p.a^2*(n+radius s)+E+p.a*z)

structure Cut where
  hi : ℤ
  lo : ℤ
  y : ℤ
  r : ℤ
  small : low (2^25) hi ∧ low (2^25) lo ∧ low (2^37) y ∧ low (2^37) r

def Cut.value (u : Cut) := M*u.hi+u.lo
def Cut.top (u : Cut) (d : ℤ) := ((d*u.hi+u.y:ℤ):Z)=((E/M:ℤ):Z)

def Private (s : ℕ) (p : Point) (X : Fin 2560 → Z) (h : Row) :=
  Q4Band.Regular p ∧ ∃ (u l : Cut) (q v w : ℤ),
    0≤q ∧ q≤65535*1025 ∧ DirectionSlack.quad v ∧ DirectionSlack.quad w ∧
    u.top p.d ∧ ((p.d*u.lo:ℤ):Z)=((M*u.y+u.r:ℤ):Z) ∧
    l.top p.a ∧ ((M*l.y:ℤ):Z)=((p.a*l.lo+l.r+1:ℤ):Z) ∧
    ((energy h+q:ℤ):Z)=(cap s:Z) ∧
    C X h p.d=Q4Band.half*((p.d*(radius s-(cap s-q))-u.value-v:ℤ):Z) ∧
    ((v+w:ℤ):Z)=(((p.d-p.a)*(cap s-q+radius s)+l.value-u.value:ℤ):Z)

def Valid (s : ℕ) (X : Fin 2560 → Z) (h : Row) :=
  ∃ p, (∀ i, lane p (X i) (h i)) ∧ (Public s p X h ∨ Private s p X h)

/--
id: F5850
from: [I0781, F4104]
keywords: [deterministic direction, supported input, least passing divisor, default]

Two first points calculated from the integer rule have the same
scale. Existence eliminates the arbitrary outside-domain default.
-/
theorem identify (x : Row) (s : ℕ) (p : Point) (q : First x s p) :
    direction s x=SquaredRadius.round x p.d := by
  have a : ∃ u, First x s u := ⟨p,q⟩
  have b := Classical.choose_spec a
  have d : (Classical.choose a).d=p.d :=
    le_antisymm (le_of_not_gt fun h => (not_lt_of_ge q.1) (b.2 _ h))
      (le_of_not_gt fun h => (not_lt_of_ge b.1) (q.2 _ h))
  rw [direction,dif_pos a,d]

private theorem bounds (s : ℕ) :
    0<radius s ∧ radius s≤cap s ∧ cap s≤2686977279 ∧ cap s-radius s≤65535*1025 := by
  unfold radius cap
  split <;> decide

private theorem moment (X : Fin 2560 → Z) (x h : Row) (d : ℤ) (a : Signed X x) :
    (dot h (err x h d):Z)=C X h d := by
  simp only [dot,err,C,Int.cast_sum,Int.cast_mul,Int.cast_sub,fun i => (a i).2]

/--
id: F5851
from: [I0781, F4104, F5845, F5850]
keywords: [public direction, jumps, first pass, sparse fallback, integer embedding]

Every jump may be adversarial. The actual change and the two
moments suffice with the checked signs and digit decomposition.
-/
theorem fallback (s : ℕ) (p : Point) (X : Fin 2560 → Z) (x h : Row)
    (a : Signed X x) (b : Cells p x h) (c : Public s p X h) :
    First x s p ∧ direction s x=h ∧ energy h≤cap s := by
  obtain ⟨j,n,y,z,hj,lo,hi,hy,hz,en,e,m,u,v⟩ := c
  choose f g r using fun i => (b i).2
  have bd := bounds s
  have jmp : (WideDirection.change x h j p.a:Z)=z := by
    simp only [WideDirection.change,Int.cast_sub,Int.cast_mul,Int.cast_ofNat,
      dot,err,Int.cast_sum,fun i => (a i).2]
    exact m
  let t : WideDirection.Certificate 2560 :=
    ⟨p,x,h,j,f,g,E,radius s,n,y,z,le_rfl,by decide,bd.1,
      fun i => by have := (a i).1; omega,fun i => (b i).1,
      fun i => (hj i).trans (by decide),fun i => (r i).1,fun i => (r i).2.1,
      fun i => congrArg _ (r i).2.2,⟨lo,by omega⟩,hy,by omega,en,
      (moment X x h p.d a).trans e,jmp,by linarith only [u],v⟩
  obtain ⟨hr,hn,_,_,good⟩ := WideDirection.exactDirection t
  exact ⟨good,(identify x s p good).trans hr,hn.le.trans hi⟩

/--
id: F5852
from: [I0781, F4016, F5501, F5848]
keywords: [interior band, split epsilon, upper threshold, lower threshold, conservative cuts]

Recover both cut inequalities before multiplying by a divisor.
The two remainders need only establish the indicated signs.
-/
theorem cuts (p : Point) (u l : Cut) (c : Q4Band.Regular p)
    (hu : u.top p.d) (eu : ((p.d*u.lo:ℤ):Z)=((M*u.y+u.r:ℤ):Z))
    (hl : l.top p.a) (el : ((M*l.y:ℤ):Z)=((p.a*l.lo+l.r+1:ℤ):Z)) :
    (0<p.a ∧ p.a<p.d) ∧ (p.d≤2^36 ∧ p.d-p.a≤2^20) ∧
    (0≤u.value ∧ u.value≤2^50) ∧ (0≤l.value ∧ l.value≤2^50) ∧
    E≤p.d*u.value ∧ p.a*l.value<E := by
  have g := grid p
  obtain ⟨k,k',_,q⟩ := c
  have mn : 256≤p.m := p.exp.symm ▸ pow_le_pow_right₀ (m:=8) (by decide : (1:ℤ)≤2) k
  have mx : p.m≤2^20 := p.exp.symm ▸ pow_le_pow_right₀ (by decide : (1:ℤ)≤2) k'
  have pa : 0<p.a := by
    rcases p.band with ⟨h,_⟩|⟨h,i,j,v⟩
    · omega
    · have e := RadiusLadder.gap _ _ h ⟨i,j⟩
      dsimp only at e
      omega
  obtain ⟨uh,ul,uy,ur⟩ := u.small
  obtain ⟨lh,ll,ly,lr⟩ := l.small
  refine ⟨⟨pa,by omega⟩,⟨by omega,by omega⟩,?_,?_,
    (splitCut _ _ _ _ _ (by omega) uh ul uy ur hu).1 eu,
    (splitCut _ _ _ _ _ (by omega) lh ll ly lr hl).2 el⟩
  all_goals unfold low at uh ul lh ll; unfold Cut.value M; omega

/--
id: F5853
from: [I0781, F3039, F4016, F4085, F4086, F4017, F5502, F5503, F5850, F5852]
keywords: [hidden normalization, direction, crossing, cap, field moments, signed carry]

The interior branch needs no predecessor edit. First lift the
energy, then control the cross term and recover the two signs.
-/
theorem hidden (s : ℕ) (p : Point) (X : Fin 2560 → Z) (x h : Row)
    (a : Signed X x) (b : Cells p x h) (rn : SquaredRadius.round x p.d=h)
    (c : Private s p X h) : First x s p ∧ direction s x=h ∧ energy h≤cap s := by
  obtain ⟨reg,u,l,q,v,w,hq,qb,hv,hw,hu,eu,hl,el,en,eq,f⟩ := c
  obtain ⟨pa,pd,pu,pl,sign⟩ := cuts p u l reg hu eu hl el
  have hd : 0<p.d := lt_trans pa.1 pa.2
  have d := bounds s
  have est := mixed h (err x h p.d) p.d (cap s) q hd.le (fun i => (b i).1)
    (fun i => by
      have := (RadiusCrossing.nearest _ _ _ hd).mp (congrFun rn i)
      unfold err
      rw [abs_le]
      omega) (by omega) ⟨hq,qb⟩ en
  have e : energy h+q=cap s := est.1
  have m : ((p.d*(radius s-(cap s-q))-u.value-v:ℤ):Z)=
      ((2*dot h (err x h p.d):ℤ):Z) := by
    rw [Int.cast_mul,Int.cast_ofNat,moment _ _ _ _ a,eq,← mul_assoc,
      show 2*Q4Band.half=1 by decide,one_mul]
  have y : 0≤energy h := sum_nonneg fun _ _ => sq_nonneg _
  have t := signs p.a p.d (radius s) (cap s-q) (dot h (err x h p.d))
    u.value l.value v w pa pd (by omega) (by omega)
    (by rw [abs_le]; omega) est.2 pu pl sign hv hw m f
  rw [show cap s-q=energy h by omega] at t
  have ok : level x E (radius s) p.d≤0 := by
    unfold level
    rw [rn,centered x h E (radius s) p.d p.d]
    linarith only [t.1]
  have prior : 0<score x h E (radius s) p.a := by
    rw [centered _ _ _ _ _ p.d]
    exact t.2
  have q0 : First x s p := by
    refine ⟨ok,fun z lt => ?_⟩
    have g := grid z
    exact (SquaredRadius.first x E (radius s) p.a p.d (by decide) d.1 pa.1
      ⟨ok,h,prior⟩).2 z.d (by omega) (RegisteredRow.adjacent p z lt)
  exact ⟨q0,(identify _ _ _ q0).trans rn,by omega⟩

/--
id: F5854
from: [I0781, F5845, F5851, F5853]
keywords: [direction, Q40, semantic lift, public branch, private branch]

The two branches have one integer interpretation on every
supported stage, even if the representation is nonunique.
-/
theorem sound (s : ℕ) (X : Fin 2560 → Z) (h : Row) (e : Valid s X h) :
    ∃ x, Signed X x ∧ direction s x=h ∧ energy h≤cap s ∧ ∃ p, First x s p := by
  obtain ⟨p,z,r⟩ := e
  obtain ⟨x,a,b,c,d⟩ := localRow p X h z
  have f : Signed X x := fun i => ⟨c i,a i⟩
  obtain ⟨i,j,k⟩ := r.elim (fallback s p X x h f b) (hidden s p X x h f b d)
  exact ⟨x,f,j,k,p,i⟩

/--
id: F5855
from: [I0781, F4422, F5854]
keywords: [implicit prefix, modular update, state recurrence, Q40, certified update]

Comparing consecutive small representatives avoids an absolute
bound on the sum of 72 updates. The increment can approach P.
-/
theorem advance (s : ℕ) (X : Fin 2560 → Z) (h x z : Row) (L : ℤ)
    (v : Valid s X h) (hx : ∀ i, |x i|<2^57) (hz : ∀ i, |z i|≤L)
    (room : L+2^58<(RoundTie.P:ℤ))
    (next : ∀ i, X i=((x i+z i:ℤ):Z)) :
    Signed X (x+z) ∧ direction s (x+z)=h ∧ energy h≤cap s ∧ ∃ p, First (x+z) s p := by
  obtain ⟨y,a,b,c,d⟩ := sound _ _ _ v
  have t : y=x+z := funext fun i => FinePrefix.bridge _ _ _ _ (a i).1 (hx i)
    (hz i) room ((a i).2.trans (next i))
  subst y
  exact ⟨a,b,c,d⟩

end
end Akita.Q4Direction
