import Akita.RadixFold
import Akita.PackedFeedback

/-! I0701. Transpose a rectangle of four integer digits using
only a fixed low return on each word. -/
namespace Akita.RadixExchange
open SharedDivisor (low)

def joinLow (L C t u : ℤ) := t%L+L*(u%C)
def joinHigh (L F C t u : ℤ) := t/L+F*(u/C)

/--
id: F5037
from: [I0514, I0545, I0609, I0701, F3459, F3669, F4116, E04972, E04973]
keywords: [digit split, rectangular domain, canonical quotient, prefix bound]

The quotient and remainder have the exact rectangular domain
of two consecutive digits.
-/
theorem cut (A B x : ℤ) (ha : 0<A) :
    low (A*B) x ↔ low A (x%A) ∧ low B (x/A) := by
  constructor
  · intro hx
    exact ⟨⟨Int.emod_nonneg x ha.ne',Int.emod_lt_of_pos x ha⟩,
      Int.ediv_nonneg hx.1 ha.le,(Int.ediv_lt_iff_lt_mul ha).mpr
        (by rw [mul_comm]; exact hx.2)⟩
  · rintro ⟨l,h⟩
    exact (DirectionCover.split _ _ _ ha).mpr ⟨_,_,l,h,(Int.emod_add_mul_ediv _ _).symm⟩

/--
id: F5038
from: [I0514, I0545, I0609, I0701, F3459, F3669, F4116, F5037, E04972, E04973]
keywords: [transposed digits, rectangular bijection, mixed radices, independent ranges]

Exchange the high part of the first word with the low part of
the second. The high cut of the result may have a different radix.
The inverse is the same operation with the inner sizes exchanged.
-/
theorem transpose (L F C A t u : ℤ) (hl : 0<L) (hf : 0<F) (hc : 0<C)
    (ht : low (L*F) t) (hu : low (C*A) u) :
    let r := joinLow L C t u
    let k := joinHigh L F C t u
    low (L*C) r ∧ low (F*A) k ∧ joinLow L F r k=t ∧ joinHigh L C F r k=u := by
  obtain ⟨t₀,t₁⟩ := (cut _ _ _ hl).mp ht
  obtain ⟨u₀,u₁⟩ := (cut _ _ _ hc).mp hu
  have unpack (x y D : ℤ) (h : 0<D) (hx : low D x) :
      (x+D*y)%D=x ∧ (x+D*y)/D=y := by
    rw [Int.add_mul_emod_self_left,Int.add_mul_ediv_left _ _ h.ne',
      Int.emod_eq_of_lt hx.1 hx.2,Int.ediv_eq_zero_of_lt hx.1 hx.2,zero_add]
    exact ⟨rfl,rfl⟩
  obtain ⟨rl,rh⟩ := unpack _ (u%C) _ hl t₀
  obtain ⟨kl,kh⟩ := unpack _ (u/C) _ hf t₁
  dsimp only [joinLow,joinHigh]
  rw [rl,rh,kl,kh,Int.emod_add_mul_ediv,Int.emod_add_mul_ediv]
  exact ⟨(DirectionCover.split _ _ _ hl).mpr ⟨_,_,t₀,u₀,rfl⟩,
    (DirectionCover.split _ _ _ hf).mpr ⟨_,_,t₁,u₁,rfl⟩,rfl,rfl⟩

/--
id: F5039
from: [I0310, I0514, I0529, I0701, F3460, E04972, E04973]
keywords: [projected quotient, affine reconstruction, digit exchange, common ring]

Over any commutative ring, one low value from each word
projects every linear request on the two transposed digits.
The cleared identity needs no inverse.
-/
theorem project {R : Type*} [CommRing R] (L F C t u t₀ t₁ u₀ u₁ α β : R)
    (ht : t=L*t₁+t₀) (hu : u=C*u₁+u₀) :
    L*C*(α*(t₀+L*u₀)+β*(t₁+F*u₁)) =
      C*(β*t+(L*α-β)*t₀)+L*(β*F*u+(C*α*L-β*F)*u₀) := by
  have a := PackedFeedback.project L t₁ t₀ t (-β) (-α) 0 0 1 1 ht
  have b := PackedFeedback.project C u₁ u₀ u (-(β*F)) (-(α*L)) 0 0 1 1 hu
  linear_combination C*a+L*b

/--
id: F5040
from: [I0514, I0545, I0701, F5038, F5039, E04972, E04973]
keywords: [linear digit requests, integer identity, transposed alphabet, two prefixes]

The common formula holds for the exact Euclidean decomposition
of any two integers, including negative inputs.
-/
theorem weighted (L F C t u α β : ℤ) :
    L*C*(α*joinLow L C t u+β*joinHigh L F C t u)=
      C*(β*t+(L*α-β)*(t%L))+L*(β*F*u+(C*α*L-β*F)*(u%C)) :=
  project _ _ _ _ _ _ _ _ _ _ _ (Int.mul_ediv_add_emod _ _).symm
    (Int.mul_ediv_add_emod _ _).symm

end Akita.RadixExchange
