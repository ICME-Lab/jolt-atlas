import Akita.PackedFeedback
import Akita.RadiusPivot
import Akita.WeakPairs

/-! I0537. Fixed support for a varying feedback gate. -/
namespace Akita.FeedbackCover
open SharedDivisor RadiusCrossing
noncomputable section

private theorem starts (B M C x : ℤ) (h : 1 ≤ M) (c : 0 ≤ C ∧ C ≤ B) :
    (∃ j, low M j ∧ low B (x-C*j)) ↔ low (B+(M-1)*C) x := by
  by_cases e : C=0
  · simp only [e,zero_mul,mul_zero,add_zero,sub_zero]
    exact ⟨fun ⟨_,_,p⟩ => p, fun p => ⟨0,⟨le_rfl,h⟩,p⟩⟩
  rw [mul_comm (M-1),← IntervalStride.image B (M-1) C x (by omega) ⟨by omega,c.2⟩]
  unfold IntervalStride.enc low
  exact ⟨fun ⟨j,⟨a,b⟩,v⟩ => ⟨j,a,by omega,v⟩,fun ⟨j,a,b,v⟩ => ⟨j,⟨a,by omega⟩,v⟩⟩

/--
id: F3605
from: [I0537, F1749, F3061, F3459, E03759, E03760]
keywords: [overlapping intervals, variable divisor, fixed dictionary, displacement bit]

A translation of one bank of M intervals reaches every integer up to
the prescribed top, including either zero stride.
-/
theorem two (B M C T x : ℤ) (h : 1 ≤ M) (c : 0 ≤ C ∧ C ≤ B)
    (t : 0 ≤ T ∧ T ≤ B+(M-1)*C) :
    (∃ j b, low M j ∧ low 2 b ∧ low B (x-C*j-T*b)) ↔
      low (B+(M-1)*C+T) x := by
  have o := starts (B+(M-1)*C) 2 T x (by decide) t
  norm_num only [show (2:ℤ)-1=1 by decide,one_mul] at o
  rw [← o]
  constructor
  · rintro ⟨j,b,hj,hb,hx⟩
    exact ⟨b,hb,(starts B M C _ h c).mp ⟨j,hj,by rwa [sub_right_comm]⟩⟩
  · rintro ⟨b,hb,hx⟩
    obtain ⟨j,hj,hv⟩ := (starts B M C _ h c).mpr hx
    exact ⟨j,b,hj,hb,by rwa [sub_right_comm]⟩

/--
id: F3606
from: [I0537, F3605, E03760]
keywords: [fixed alphabet, arbitrary width, clipped stride, integer interval]

Every target between B and 2MB has an exact cover without changing
the digit ranges when the number of inner steps is at most B.
-/
theorem every (B M D : ℤ) (hm : 2 ≤ M ∧ M ≤ B+1)
    (hd : B ≤ D ∧ D ≤ 2*M*B) :
    ∃ C T, 0 ≤ C ∧ C ≤ B ∧ 0 ≤ T ∧ T ≤ B+(M-1)*C ∧
      ∀ x, (∃ j b, low M j ∧ low 2 b ∧ low B (x-C*j-T*b)) ↔ low D x := by
  have ok (C : ℤ) (c : 0 ≤ C ∧ C ≤ B)
      (t : 0 ≤ D-(B+(M-1)*C) ∧ D-(B+(M-1)*C) ≤ B+(M-1)*C) :
      ∀ x, (∃ j b, low M j ∧ low 2 b ∧ low B (x-C*j-(D-(B+(M-1)*C))*b)) ↔ low D x :=
    fun x => by rw [two B M _ _ x (by omega) c t,add_sub_cancel]
  by_cases h : M*B ≤ D
  · have t : 0 ≤ D-(B+(M-1)*B) ∧ D-(B+(M-1)*B) ≤ B+(M-1)*B := by
      constructor <;> linarith
    exact ⟨B,_,by omega,le_rfl,t.1,t.2,ok B ⟨by omega,le_rfl⟩ t⟩
  let C := (D-B)/(M-1)
  have pos : 0 < M-1 := by omega
  have c : 0 ≤ C ∧ C ≤ B := by
    refine ⟨Int.ediv_nonneg (by omega) pos.le,le_of_lt ((Int.ediv_lt_iff_lt_mul pos).mpr ?_)⟩
    linarith
  have e : D-(B+(M-1)*C) = (D-B)%(M-1) := by rw [Int.emod_def]; unfold C; ring
  have t : 0 ≤ D-(B+(M-1)*C) ∧ D-(B+(M-1)*C) ≤ B+(M-1)*C := by
    rw [e]
    have := Int.emod_lt_of_pos (D-B) pos
    have := mul_nonneg pos.le c.1
    exact ⟨Int.emod_nonneg _ pos.ne',by omega⟩
  exact ⟨C,_,c.1,c.2,t.1,t.2,ok C c t⟩

/--
id: F3607
from: [I0537, F3605, E03759, E03763]
keywords: [gate scaling, exact affine stride, overlap, dyadic clock]

For a target 2MC the bit displacement is affine in C.
-/
theorem affine (B M C x : ℤ) (hm : 1 ≤ M) (hc : 0 ≤ C ∧ C ≤ B)
    (cover : B ≤ (M+1)*C) :
    (∃ j b, low M j ∧ low 2 b ∧ low B (x-C*j-((M+1)*C-B)*b)) ↔
      low (2*M*C) x := by
  rw [two B M _ _ x hm hc ⟨by linarith,by linarith⟩,
    show B+(M-1)*C+((M+1)*C-B)=2*M*C by ring]

def valid (g r s : ℤ) := ∃ j b t, low 256 j ∧ low 2 b ∧ low 128 t ∧
    low 65536 (r-256*g*j-(65792*g-65536)*b) ∧ low 65536 (s-65536*t)

/--
id: F3608
from: [I0537, F1737, F3459, F3607, E03759, E03763]
keywords: [Gated DeltaNet, innovation, query, fixed dictionary, independent high digits]

One byte, one bit and seven independent bits cover the exact remainder
rectangle at every positive gate and the effective zero-gate divisor.
-/
theorem rectangle (g r s : ℤ) (hg : 1 ≤ g ∧ g ≤ 256) :
    valid g r s ↔ low (131072*g) r ∧ low 8388608 s := by
  have j := affine 65536 256 (256*g) r (by decide) ⟨by omega,by omega⟩ (by omega)
  rw [show (256+1)*(256*g)=65792*g by ring,show 2*256*(256*g)=131072*g by ring] at j
  have t := starts 65536 128 65536 s (by decide) (by decide)
  rw [show (65536:ℤ)+(128-1)*65536=8388608 by decide] at t
  rw [← j,← t]
  unfold valid
  exact ⟨fun ⟨i,b,k,hi,hb,hk,x,y⟩ => ⟨⟨i,b,hi,hb,x⟩,⟨k,hk,y⟩⟩,
    fun ⟨⟨i,b,hi,hb,x⟩,⟨k,hk,y⟩⟩ => ⟨i,b,k,hi,hb,hk,x,y⟩⟩

/--
id: F3609
from: [I0537, F3039, F3449, F3608, E03759]
keywords: [signed rounding, ties upward, current write, exact feedback]

The two divisions select their independent nearest decisions in causal
order. The second numerator can include any integer multiple of U.
-/
theorem nearestPair (g m l h U Y : ℤ) (hg : 1 ≤ g ∧ g ≤ 256) :
    valid g (m+65536*g-131072*g*U) (l+h*U+4194304-8388608*Y) ↔
    rn m (131072*g) = U ∧ rn (l+h*U) 8388608 = Y := by
  rw [rectangle _ _ _ hg,nearest _ _ _ (by omega),nearest _ _ _ (by decide)]
  unfold low
  omega

/--
id: F3610
from: [I0537, F3460, F3608, E03759]
keywords: [linear terminal, same step feedback, variable stride, fixed-key lookup]

The displacement can be grouped with the byte before one multiplication
by the row gate. The other read has no gate product.
-/
theorem projected {F : Type*} [CommRing F] (p q r s g j b t : F) :
    p*(r-256*g*j-(65792*g-65536)*b)+q*(s-65536*t) =
      p*(r+65536*b)+q*(s-65536*t)-256*p*g*(j+257*b) := by ring

/--
id: F3611
from: [I0537, F3548, F3549, F3608, E03759]
keywords: [balanced digits, Akita, three planes, signed byte, weak opening]

The centered coordinates fit the triple radius and use exactly the
dictionary size of one ordinary range.
-/
theorem size (j b t : ℤ) (hj : low 256 j) (hb : low 2 b) (ht : low 128 t) :
    |j-128| ≤ 128 ∧ |b-1| ≤ 1 ∧ |t-64| ≤ 64 ∧
    (256:ℕ)*2*128 = 65536 := by
  unfold low at *
  rw [abs_le,abs_le,abs_le]
  omega

end
end Akita.FeedbackCover
