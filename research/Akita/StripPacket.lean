import Akita.StripOrder

/-! I0697. Arithmetic equivalence for the entire scale band.
A direction is defined by the upper words. The source may already
be bound by an independent congruence over the base modulus. -/
namespace Akita.StripPacket
open NearLift StripOrder StripAddress StripPair
open RatioDirection (cert num den)
open RatioBand (band)
open HeadCover (dot)

def localPair {N D : ℤ} (c : Choice N D) (x h : ℤ) :=
  ∃ u w l, small u w l ∧ dir c.plan u w=h ∧
    (x : ZMod m)=((top c.plan u w+l:ℤ) : ZMod m)

def packet (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S)) :=
  totals x h S P ∧ band (2*P) (A+S) ∧ ∀ i, localPair c (x i) (h i)

/--
id: F4962
from: [I0659, I0695, I0697, F4510, F4894, F4955, F4959, F4960, E04926, E04936]
keywords: [integer source lift, implicit low, full input, exact rounding]

Once the direction has the energy cap, a bounded input and the
virtual low recover the true source and the original rounding rule.
-/
theorem position {N D : ℤ} (c : Choice N D) (x h : ℤ)
    (hn : 0 < N) (src : |x| ≤ 2^62) (cap : |h| ≤ 8208) (ok : localPair c x h) :
    |x| ≤ J ∧ RadiusCrossing.rn (D*x) N=h := by
  obtain ⟨u,w,l,sm,rfl,eq⟩ := ok
  have e := (sound c.plan u w l sm).2
  have bd := source c _ _ cap e
  have same : x=top c.plan u w+l := by
    apply CenteredLift.distance _ _ 1 0 (by decide) eq
    norm_num [m,J] at src bd ⊢
    omega
  rw [same]
  exact ⟨bd,(NearComparison.nearest _ _ _ _ _ _ _ _ hn c.pos rfl cap c.fit).mpr e⟩

/--
id: F4963
from: [I0659, I0696, I0697, F4510, F4912, F4955, F4959, F4962, E04926, E04936]
keywords: [public totals, arbitrary plan, norm then source then dot, exact packet]

Recover both public integers and the complete ratio certificate.
The comparison is used only after the preliminary energy lift.
-/
theorem accepted (x h : Row) (S P : ℤ) (c : Choice (2*P) (A+S))
    (src : ∀ i, |x i| ≤ 2^62) (ok : packet x h S P c) :
    RatioDirection.norm h=S ∧ dot x h=P ∧ cert x h 8192 (2*P) (A+S) := by
  obtain ⟨tot,_,cells⟩ := ok
  have raw (i : Fin 1024) : |h i| ≤ 524288 := by
    obtain ⟨u,w,l,sm,eq,_⟩ := cells i
    rw [← eq]
    exact (sound c.plan u w l sm).1
  obtain ⟨sq,cap⟩ := energy x h S P tot raw
  obtain ⟨bd,pp,pw,_,pm⟩ := tot
  have hn : 0 < 2*P := by omega
  have hd : 0 < A+S := by rw [abs_le] at bd; norm_num [A,W] at bd ⊢; omega
  have localOk (i : Fin 1024) := position c _ _ hn (src i) (cap i) (cells i)
  have bound := dotBound x h (fun i => (localOk i).1)
    (by rw [sq]; linarith only [(abs_le.mp bd).2])
  have product : dot x h=P := by
    apply CenteredLift.distance _ _ 1 0 (by decide) pm
    norm_num [m,J,W,abs_of_pos pp] at pw bound ⊢
    omega
  refine ⟨sq,product,hn,hd,?_,funext fun i => (localOk i).2⟩
  change (A+S)*(2*dot x h)=2*P*(A+RatioDirection.norm h)
  rw [product,sq,mul_comm]

/--
id: F4964
from: [I0684, I0695, I0696, I0697, F4754, F4899, F4961, E04935, E04936]
keywords: [scale invariance, canonical fraction, explicit moment, band transfer]

Any valid description in the band puts the actual pair of
totals in precisely the same half-open band.
-/
theorem original (x h : Row) (p q : ℤ) (ok : cert x h 8192 p q) (reg : band p q) :
    band (num x h) (den 8192 h) := by
  have d := RatioDirection.positive 8192 h (by decide)
  have qpos := ok.2.1
  have eq := ok.2.2.1
  constructor
  · apply le_of_mul_le_mul_left _ qpos
    linarith only [eq,mul_le_mul_of_nonneg_right reg.1 d.le]
  · apply lt_of_mul_lt_mul_left _ qpos.le
    linarith only [eq,mul_lt_mul_of_pos_right reg.2 d]

/--
id: F4965
from: [I0684, I0696, I0697, F4894, F4899, F4914, F4956, F4961, F4964, E04935, E04936]
keywords: [uniform author, any approximation, full ties, complete coverage]

All plans built from the honest totals work on all coordinates.
No multiplicity bound or position selection is part of the claim.
-/
theorem covered (x h : Row) (p q : ℤ) (ok : cert x h 8192 p q) (reg : band p q)
    (c : Choice (num x h) (den 8192 h)) :
    packet x h (RatioDirection.norm h) (dot x h) c := by
  obtain ⟨src,cap⟩ := honest x h p q ok reg
  have full := NearRatio.full _ _ _ _ _ (by decide) ok
  refine ⟨supply _ _ _ _ src ok,original x h p q ok reg,fun i => ?_⟩
  have cut := (NearComparison.nearest _ _ _ _ _ _ _ _ full.1 c.pos
    rfl (cap i) c.fit).mp (congrFun full.2.2.2 i)
  have ha : 0 < c.a := by have := c.left; have := c.pos; omega
  obtain ⟨u,w,l,sm,eq,s⟩ := StripPair.complete c.plan (x i) (h i) ha (cap i) cut
  exact ⟨u,w,l,sm,eq,congrArg (fun t : ℤ => (t : ZMod m)) s.symm⟩

/--
id: F4966
from: [I0684, I0695, I0697, F4754, F4891, F4958, F4963, F4964, F4965, E04926, E04936]
keywords: [directory elimination, arithmetic equivalence, complete scale band, virtual word]

With the same independent input bound, the three-word relation
and the earlier position-directory relation accept identical rows.
Neither cryptographic authentication nor model quality is asserted.
-/
theorem exactBand (x h : Row) (src : ∀ i, |x i| ≤ 2^62) :
    (∃ S P, ∃ c : Choice (2*P) (A+S), packet x h S P c) ↔ RatioBand.packet x h := by
  rw [RatioBand.exactBand x h src]
  constructor
  · rintro ⟨S,P,c,w⟩
    exact ⟨_,_,(accepted x h S P c src w).2.2,w.2.1⟩
  · rintro ⟨p,q,hp,reg⟩
    have ok : cert x h 8192 p q := hp
    obtain ⟨c⟩ := available _ _ (RatioDirection.positive 8192 h (by decide))
      (original x h p q ok reg)
    exact ⟨_,_,c,covered x h p q ok reg c⟩

end Akita.StripPacket
