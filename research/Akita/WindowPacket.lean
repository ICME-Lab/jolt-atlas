import Akita.WindowPair
import Akita.WindowLift

/-! I0699. The 15+16+16 representation in the entire original
scale band, with only an independent cap on the source. -/
namespace Akita.WindowPacket
open NearLift WindowPair StripGrid
open StripAddress (B)
open StripPair (Plan dir top)
open RatioDirection (cert num den)
open RatioBand (band)
open HeadCover (dot)
open SharedDivisor (low)

structure Choice (N D : ℤ) where
  a : ℤ
  b : ℤ
  fit : 16383*|b*N-a*D|<D
  plan : Plan a b (b*N-a*D)
  t : ℤ
  size : t≤K plan.m
  room : 16385+upper plan.m a b plan.v-lower plan.m a b plan.v≤b*t

variable {N D : ℤ}

def localPair (c : Choice N D) (x h : ℤ) :=
  ∃ u w l, low 32768 u ∧ low 65536 w ∧ low 65536 l ∧
    dir c.plan (old c.plan c.t u w) w=h ∧
    (x : ZMod m)=((top c.plan (old c.plan c.t u w) w+l:ℤ) : ZMod m)

def packet (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S)) :=
  B c.plan.m*c.t=32768 ∧ totals x h S P ∧ band (2*P) (A+S) ∧ ∀ i, localPair c (x i) (h i)

/--
id: F5007
from: [I0697, I0698, I0699, F4957, F4995, F4997, F5003, E04951, E04956]
keywords: [uniform public plan, short order, denominator bound, fifteen bit word]

Public totals anywhere in the band admit a row plan with
a 15-bit first address and at most twelve binary residue digits
taken from that address.
-/
theorem available (N D : ℤ) (hd : 0<D) (reg : band N D) :
    ∃ c : Choice N D, B c.plan.m*c.t=32768 ∧ c.plan.m≤14 := by
  obtain ⟨a,b,hb,cap,cop,fit⟩ := StripOrder.reduce N D 16383 hd (by decide)
  obtain ⟨l,u⟩ := WindowLift.sides N D a b hd reg hb
    (by have := abs_nonneg (b*N-a*D); omega)
  obtain ⟨p,lim,room⟩ := WindowWidth.existsPlan a b (b*N-a*D) hb cap l u cop
  obtain ⟨_,pos,eq,sz⟩ := WindowWidth.sizes p.m p.shape.first p.shape.last
  exact ⟨⟨a,b,fit,p,WindowWidth.T p.m,by omega,room⟩,sz,lim⟩

/--
id: F5008
from: [I0697, I0698, I0699, F5000, F5006, E04955, E04956]
keywords: [signed comparison, arbitrary addresses, exact normalized row, verified totals]

For arbitrary addresses, recover all totals and the original
normalized direction, including ties of either sign.
-/
theorem accepted (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S))
    (src : ∀ i, |x i|≤2^62) (ok : packet x h S P c) :
    RatioDirection.norm h=S ∧ dot x h=P ∧ cert x h 8192 (2*P) (A+S) := by
  obtain ⟨size,tot,reg,keys⟩ := ok
  apply WindowLift.accepted x h S P c.a c.b _ c.plan.shape.pos rfl c.fit src tot reg
  intro i
  obtain ⟨u,w,l,hu,hw,hl,eq,me⟩ := keys i
  rw [← size] at hu
  rw [← eq]
  have s := sound c.plan c.t u w l c.size ⟨hu,hw,hl⟩
  exact ⟨s.1,_,me,s.2⟩

/--
id: F5009
from: [I0684, I0697, I0698, I0699, F4756, F4761, F4914, F4961, F4964, F4979, F5002, F5003, E04956]
keywords: [honest encoding, clipped interval, exact signed endpoints, public word size]

All honest rows can use any such plan at their own totals.
The radius is applied to the author before the window is cut.
-/
theorem covered (x h : Row) (p q : ℤ) (ok : cert x h 8192 p q) (reg : band p q)
    (c : Choice (num x h) (den 8192 h)) (size : B c.plan.m*c.t=32768) :
    packet x h (RatioDirection.norm h) (dot x h) c := by
  have full := StripPacket.original x h p q ok reg
  have pos := c.plan.shape.pos
  have approx := c.fit
  have ha : 0<c.a := by
    have nn := abs_nonneg (c.b*num x h-c.a*den 8192 h)
    have := (WindowLift.sides _ _ c.a c.b (by omega) full pos (by omega)).1
    omega
  have cap := RatioBox.closed x 8192 p q (by decide) ok.1
    (fun z _ => RatioDirection.upper _ _ _ _ _ ok z)
  rw [ok.2.2.2] at cap
  have cells := InnerOrder.covered x h c.a c.b 8192 _ p q (by decide) ha pos rfl approx ok
  have src := (StripOrder.honest x h p q ok reg).1
  refine ⟨size,supply _ _ _ _ src ok,full,fun i => ?_⟩
  obtain ⟨u,w,l,⟨hu,hw,hl⟩,eq,e⟩ :=
    complete c.plan c.t (x i) (h i) c.size c.room ha (cap i) (cells i)
  rw [size] at hu
  exact ⟨u,w,l,hu,hw,hl,eq,congrArg (fun t : ℤ => (t : ZMod m)) e.symm⟩

/--
id: F5010
from: [I0695, I0697, I0698, I0699, F4754, F4891, F4964, F4966, F5007, F5008, F5009, E04951, E04956]
keywords: [forty seven bits, no position directory, arithmetic equivalence, virtual low]

The 15+16+16 relation accepts exactly the earlier scale band.
The low word has unit coefficient and no coordinate needs an
exception entry. This is an arithmetic equivalence.
-/
theorem exactBand (x h : Row) (src : ∀ i, |x i|≤2^62) :
    (∃ S P, ∃ c : Choice (2*P) (A+S), packet x h S P c) ↔ RatioBand.packet x h := by
  rw [RatioBand.exactBand x h src]
  constructor
  · rintro ⟨S,P,c,w⟩
    exact ⟨_,_,(accepted x h S P c src w).2.2,w.2.2.1⟩
  · rintro ⟨p,q,hp,reg⟩
    have ok : cert x h 8192 p q := hp
    obtain ⟨c,w,_⟩ := available _ _ (RatioDirection.positive 8192 h (by decide))
      (StripPacket.original x h p q ok reg)
    exact ⟨_,_,c,covered x h p q ok reg c w⟩

end Akita.WindowPacket
