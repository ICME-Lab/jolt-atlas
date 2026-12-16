import Akita.HeadCells
import Akita.WeakTags

/-! I0526. Two labels for one large energy cell, with one untyped virtual
low and at most three typed high words at fixed radix powers. -/
namespace Akita.HeadTiles
open SharedDivisor Finset
abbrev F := ZMod HeadCells.P
abbrev B : ℤ := 65536
def ends (L U N o : ℤ) := o=L ∨ o=U+1-N

/--
id: F3538
from: [I0526, F3259, F3535, E03699]
keywords: [energy interval, overlapping tiles, field lift, endpoint choice]

A canonical field energy belongs to the original inclusive cell exactly
when one of two unscaled differences has the specified length.
-/
theorem tile (L U N R : ℤ) (cap : 0 ≤ R ∧ R < HeadCells.P)
    (bounds : 0 ≤ L ∧ U < HeadCells.P) (width : N ≤ U-L+1 ∧ U-L+1 ≤ 2*N) :
    L ≤ R ∧ R ≤ U ↔
    ∃ o y, ends L U N o ∧ low N y ∧ (R:F) = ((o+y:ℤ):F) := by
  constructor
  · intro h
    by_cases a : R-L < N
    · exact ⟨L,R-L,Or.inl rfl,⟨by omega,a⟩,by ring_nf⟩
    · refine ⟨U+1-N,R-(U+1-N),Or.inr rfl,⟨by omega,by omega⟩,?_⟩
      ring_nf
  · rintro ⟨o,y,chosen,⟨h,j⟩,e⟩
    have eq := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ HeadCells.P).mp e
    have ok : L ≤ o+y ∧ o+y ≤ U := by rcases chosen with t|t <;> omega
    have z : o+y-R=0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs eq (by omega)
    omega

/--
id: F3539
from: [I0526, F1737, E03700]
keywords: [mixed radix, interval decomposition, positive factor]

Splitting off any positive low radix works even for a singleton high part.
-/
theorem splitLow (a b x : ℤ) (ha : 0 < a) :
    low (a*b) x ↔ ∃ i j, low a i ∧ low b j ∧ x=i+a*j := by
  have t := digit a 0 b x ha
  rw [mul_zero] at t
  constructor
  · intro h
    obtain ⟨j,hj,hi⟩ := t.mpr h
    exact ⟨_,j,hi,hj,by ring⟩
  · rintro ⟨i,j,hi,hj,e⟩
    apply t.mp
    exact ⟨j,hj,by rw [e,add_sub_cancel_right]; exact hi⟩

/--
id: F3540
from: [I0526, F3539, E03700]
keywords: [fixed radix, zero limb, typed digit, interval, mixed radix]

When the low alphabets are filled first, fixed physical powers agree
with the logical mixed radix on every valid word.
-/
theorem radix (m n r i j k : ℤ) (hm : n=1 ∨ m=B) (hn : r=1 ∨ n=B)
    (hj : low n j) (hk : low r k) :
    i+m*(j+n*k)=i+B*(j+B*k) := by
  unfold low at *
  unfold B at *
  rcases hn with a|a
  · rw [show k=0 by omega]
    rcases hm with h|h
    · rw [show j=0 by omega]; ring
    · rw [h]
      ring
  · rw [a,show m=65536 by omega]

def signedSlot (a x : ℤ) := low a (x+a/2)
def offset (o m n r : ℤ) := o+B/2+B*(m/2+B*(n/2+B*(r/2)))
def word (l i j k : ℤ) := l+B*(i+B*(j+B*k))

/--
id: F3541
from: [I0526, F3539, F3540, E03700]
keywords: [signed digits, implicit low, energy tile, base field, fixed coefficients]

All changing digit centers move into a single additive table value.
The representation works in both directions.
-/
theorem words (o m n r x : ℤ) (pm : 0<m) (pn : 0<n)
    (hm : n=1 ∨ m=B) (hn : r=1 ∨ n=B) :
    low (B*(m*(n*r))) x ↔ ∃ l i j k, signedSlot B l ∧
      signedSlot m i ∧ signedSlot n j ∧ signedSlot r k ∧
      o+x = offset o m n r + word l i j k := by
  constructor
  · intro ok
    obtain ⟨l,y,hl,hy,hx⟩ := (splitLow B _ _ (by decide)).mp ok
    obtain ⟨i,z,hi,hz,ey⟩ := (splitLow m _ _ pm).mp hy
    obtain ⟨j,k,hj,hk,ez⟩ := (splitLow n _ _ pn).mp hz
    refine ⟨l-B/2,i-m/2,j-n/2,k-r/2,?_,?_,?_,?_,?_⟩
    · simpa [signedSlot] using hl
    · simpa [signedSlot] using hi
    · simpa [signedSlot] using hj
    · simpa [signedSlot] using hk
    · rw [hx,ey,ez,radix _ _ _ i _ _ hm hn hj hk]
      unfold offset word
      ring
  · rintro ⟨l,i,j,k,hl,hi,hj,hk,eqn⟩
    have e := radix _ _ _ (i+m/2) _ _ hm hn hj hk
    apply (splitLow B _ _ (by decide)).mpr
    refine ⟨_,i+m/2+m*(j+n/2+n*(k+r/2)),hl,?_,?_⟩
    · exact (splitLow m _ _ pm).mpr ⟨_,_,hi,(splitLow n _ _ pn).mpr ⟨_,_,hj,hk,rfl⟩,rfl⟩
    · rw [e]
      unfold offset word at eqn
      linear_combination eqn

/--
id: F3542
from: [I0526, F3538, F3541, E03699, E03700]
keywords: [query, key, head energy, interval lookup, signed representation]

A single fixed low plus the authenticated high alphabets suffice for a
canonical energy, including endpoints touching the prime.
-/
theorem cell (L U N R m n r : ℤ) (cap : 0 ≤ R ∧ R < HeadCells.P)
    (bounds : 0 ≤ L ∧ U < HeadCells.P) (width : N ≤ U-L+1 ∧ U-L+1 ≤ 2*N)
    (factor : N=B*(m*(n*r))) (pm : 0<m) (pn : 0<n)
    (hm : n=1 ∨ m=B) (hn : r=1 ∨ n=B) :
    L ≤ R ∧ R ≤ U ↔ ∃ o l i j k, ends L U N o ∧ signedSlot B l ∧
      signedSlot m i ∧ signedSlot n j ∧ signedSlot r k ∧
      (R:F)=((offset o m n r+word l i j k:ℤ):F) := by
  rw [tile _ _ _ _ cap bounds width,factor]
  constructor
  · rintro ⟨o,y,ho,hy,e⟩
    obtain ⟨l,i,j,k,hl,hi,hj,hk,h⟩ := (words o _ _ _ y pm pn hm hn).mp hy
    exact ⟨o,l,i,j,k,ho,hl,hi,hj,hk,by rw [e,h]⟩
  · rintro ⟨o,l,i,j,k,ho,hl,hi,hj,hk,e⟩
    refine ⟨o,offset o m n r+word l i j k-o,ho,?_,?_⟩
    · exact (words o _ _ _ _ pm pn hm hn).mpr ⟨l,i,j,k,hl,hi,hj,hk,by ring⟩
    · rw [show o+(offset o m n r+word l i j k-o)=offset o m n r+word l i j k by ring]; exact e

/--
id: F3543
from: [I0526, F3529, F3541, E03700]
keywords: [label table, common rows, deterministic tag, terminal projection]

One row direction for all four leaves permits one weighted function of
the label in the final linear expression.
-/
theorem terminal {K J : Type*} [CommRing K] [Fintype J]
    (a b c d κ D : K) (w R o i j k u v t : J → K) :
    (∑ z, w z*(a*(R z-o z-D*(i z+D*(j z+D*k z)))+
        b*(i z+κ*u z)+c*(j z+κ*v z)+d*(k z+κ*t z))) =
    (∑ z, w z*(a*R z+(b-a*D)*i z+(c-a*D^2)*j z+(d-a*D^3)*k z))+
    ∑ z, w z*(κ*(b*u z+c*v z+d*t z)-a*o z) := by
  rw [←sum_add_distrib]
  exact sum_congr rfl fun z _ => by ring

end Akita.HeadTiles
