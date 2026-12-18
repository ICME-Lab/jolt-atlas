import Akita.OctalPair
import Akita.WindowLift

/-! I0701. Complete normalization with four octal returns,
five fixed second-word functions and a virtual source low. -/
namespace Akita.OctalPacket
open NearLift OctalPair
open StripAddress (small)
open OctalFrame (Plan existsPlan)
open RatioDirection (cert num den)
open RatioBand (band)
open HeadCover (dot)

structure Choice (N D : ℤ) where
  a : ℤ
  b : ℤ
  fit : 16383*|b*N-a*D|<D
  plan : Plan a b (b*N-a*D)

variable {N D : ℤ}

def localPair (c : Choice N D) (x h : ℤ) :=
  ∃ u w l, small u w l ∧ dir c.plan u w=h ∧
    (x : ZMod m)=((top c.plan u w+l:ℤ) : ZMod m)

def packet (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S)) :=
  totals x h S P ∧ band (2*P) (A+S) ∧ ∀ i, localPair c (x i) (h i)

/--
id: F5050
from: [I0697, I0698, I0699, I0701, F4957, F5003, F5007, F5045, E04975]
keywords: [row plan, reduced approximation, full scale band, uniform basis]

Every positive denominator in the scale band admits a plan.
-/
theorem available (N D : ℤ) (hd : 0<D) (reg : band N D) :
    Nonempty (Choice N D) := by
  obtain ⟨a,b,hb,cap,cop,fit⟩ := StripOrder.reduce N D 16383 hd (by decide)
  obtain ⟨l,u⟩ := WindowLift.sides N D a b hd reg hb
    (by have := abs_nonneg (b*N-a*D); omega)
  obtain ⟨p⟩ := existsPlan a b (b*N-a*D) hb cap l u cop
  exact ⟨⟨a,b,fit,p⟩⟩

/--
id: F5051
from: [I0697, I0698, I0699, I0701, F4978, F5006, F5008, F5048, E04975]
keywords: [trusted source cap, signed soundness, total lifting, preliminary direction]

The direction cap obtained from the frame is sufficient to lift
all totals in order and recover the exact signed relation.
-/
theorem accepted (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S))
    (src : ∀ i, |x i|≤2^62) (ok : packet x h S P c) :
    RatioDirection.norm h=S ∧ dot x h=P ∧ cert x h 8192 (2*P) (A+S) := by
  obtain ⟨tot,reg,keys⟩ := ok
  apply WindowLift.accepted x h S P c.a c.b _ c.plan.shape.pos rfl c.fit src tot reg
  intro i
  obtain ⟨u,w,l,sm,eq,me⟩ := keys i
  rw [← eq]
  have s := sound c.plan u w l sm
  exact ⟨s.1,_,me,s.2⟩

/--
id: F5052
from: [I0684, I0697, I0698, I0699, I0701, F4756, F4761, F4914, F4961, F4964, F4979, F5003, F5009, F5049, E04975]
keywords: [honest row, endpoint ties, complete image, exact direction]

Every honest row admits addresses under any plan at the real totals.
-/
theorem covered (x h : Row) (p q : ℤ) (ok : cert x h 8192 p q) (reg : band p q)
    (c : Choice (num x h) (den 8192 h)) :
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
  refine ⟨supply _ _ _ _ src ok,full,fun i => ?_⟩
  obtain ⟨u,w,l,sm,eq,e⟩ := complete c.plan (x i) (h i) ha (cap i) (cells i)
  exact ⟨u,w,l,sm,eq,congrArg (fun t : ℤ => (t : ZMod m)) e.symm⟩

/--
id: F5053
from: [I0695, I0697, I0698, I0699, I0701, F4754, F4891, F4964, F4966, F5010, F5050, F5051, F5052, E04975]
keywords: [three ordinary words, signed normalization, arithmetic equivalence, octal decoder]

The new relation is equivalent to the original scale band
with the same independent input cap. The only low word enters
linearly, and no extra locations accompany the addresses.
-/
theorem exactBand (x h : Row) (src : ∀ i, |x i|≤2^62) :
    (∃ S P, ∃ c : Choice (2*P) (A+S), packet x h S P c) ↔ RatioBand.packet x h := by
  rw [RatioBand.exactBand x h src]
  constructor
  · rintro ⟨S,P,c,w⟩
    exact ⟨_,_,(accepted x h S P c src w).2.2,w.2.1⟩
  · rintro ⟨p,q,hp,reg⟩
    have ok : cert x h 8192 p q := hp
    obtain ⟨c⟩ := available _ _ (RatioDirection.positive 8192 h (by decide))
      (StripPacket.original x h p q ok reg)
    exact ⟨_,_,c,covered x h p q ok reg c⟩

end Akita.OctalPacket
