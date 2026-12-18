import Akita.MaskSource

/-! I0714, I0716. One full independent binary word per site. -/
namespace Akita.BinaryCost
open Finset EdgePair EdgeTrial MaskSource ShortRectangle
open RoundTie (P)
noncomputable section
variable {I U : Type}
abbrev Support (U I : Type) := Site I → U → Bool
def pattern : Bits (Support U I) U I := fun f u p => f p u
def raw (r : I → Sheet) (p : Site I) (_ : Unit) := out (r p.1) p.2
def digit (s : Site I → ℤ) (p : Site I) (a : U → Bool) (u : U) := s p*bit (a u)

/--
id: F5389
from: [I0504, I0714, F3404, F3473, E05135, E05136]
keywords: [unit difference, signed subset, distinct binary word]

Sign changes preserve the unit-difference property.
-/
theorem distinct (s : Site I → ℤ) (hs : unit s) :
    BlockFilter.distinct (digit (U:=U) s) := by
  intro p a b h
  obtain ⟨u,d⟩ := Function.ne_iff.mp h
  refine ⟨u,?_⟩
  unfold digit
  rw [← mul_sub,abs_mul,hs,one_mul]
  cases ha : a u <;> cases hb : b u <;> simp [ha,hb,bit] at d ⊢

variable [Fintype I]
def bias (r : I → Sheet) (s : Site I → ℤ) (o : U → ZMod P) (u : U) (_ : Unit) :=
  (∑ p, (half : ZMod P)*(s p : ZMod P)*raw r p ())+o u

/--
id: F5390
from: [I0504, I0516, I0714, I0716, F3473, F5385, E05135, E05136]
keywords: [centered lanes, signed shift, common offset, base-field identity]

For each fixed choice of signs the signed read is a subset response
with a fixed shift, even when its supplied offset is arbitrary.
-/
theorem centered (r : I → Sheet) (s : Site I → ℤ) (o : U → ZMod P)
    (f : Support U I) (u : U) :
    exactRead r (signed s pattern f) u-o u =
      BlockFilter.block (raw r) (digit s) f u ()-bias r s o u () := by
  unfold bias BlockFilter.block
  rw [← sub_sub,← sum_sub_distrib]
  congr 1
  rw [Fintype.sum_prod_type]
  unfold exactRead
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  simp only [MaskSource.signed,pattern,digit,raw,spin,Int.cast_mul,Int.cast_sub,Int.cast_one]
  rw [show ((2:ℤ) : ZMod P)=2 by norm_num]
  linear_combination (s (i,j) : ZMod P)*(bit (f (i,j) u) : ZMod P)*
    out (r i) j * (MaskSource.signs false).2

/--
id: F5391
from: [I0504, I0516, I0714, I0716, F3473, F5380, F5389, F5390, E05135, E05136]
keywords: [support price, binary response, arbitrary offset, full row array]

For b independent bits per site the rare-set fraction is at most
2⁻ᵇ. All sites share one set of replies.
-/
theorem cost [Fintype U] [DecidableEq U] [DecidableEq I] (r : I → Sheet) (s : Site I → ℤ) (hs : unit s)
    (o : U → ZMod P) (K : ℤ) (lim : 2*K≤134217726) :
    price r (signed s pattern) o K (2^Fintype.card U) 1 := by
  intro i j bad z pass
  have nz : ¬near (2*K) (raw r (i,j) ()) := by
    rintro ⟨a,b,e⟩
    exact bad ⟨a,b.trans lim,e⟩
  have valid (f : Support U I) (mem : f ∈ z) :
      CenteredLanes.fit (raw r) (digit s) K (bias r s o) f := by
    have h := pass f mem
    unfold fits near at h
    choose y a t using h
    refine ⟨fun u _ => y u,fun u _ => a u,fun u _ => ?_⟩
    exact (t u).trans (centered r s o f u)
  have q := CenteredLanes.countOffset _ _ _ (distinct s hs) _ _ nz _ z valid
  rw [Fintype.card_fun,Fintype.card_bool] at q
  exact q.trans_eq (one_mul _).symm

/--
id: F5392
from: [I0714, I0716, F5382, F5385, F5386, F5388, E05132, E05137]
keywords: [511 rows, deterministic envelope, binary masks, short answer encoding]

Every binary mask works without a retry on up to 511 rows, even
with arbitrary fixed signs. The tighter answer range has a full
two-address realization.
-/
theorem complete {A : Type} (r : I → Sheet) (tr : ∀ i, real (r i))
    (card : Fintype.card I≤511) (s : Site I → ℤ) (hs : unit s)
    (m : Bits A U I) (f : A) (u : U) :
    ∃ a b, SharedDivisor.low 16384 a ∧ SharedDivisor.low 16384 b ∧
      (ReplyAddress.direct a b : ZMod P) = exactRead r (signed s m f) u-shift r := by
  have le : |total r s (m f u)|≤2*67108608 := by
    unfold total
    apply (abs_sum_le_sum_abs _ _).trans
    unfold MaskSource.unit at hs
    simp only [abs_mul,hs,(MaskSource.signs _).1,one_mul]
    have z := (size r tr).1
    omega
  obtain ⟨y,c,e⟩ := witness r tr s hs m 67108608 f u le
  rw [abs_le] at c
  obtain ⟨a,b,x,z,h⟩ := ReplyAddress.encode y (by unfold ReplyAddress.K; omega)
    (by unfold ReplyAddress.K; omega)
  exact ⟨a,b,x,z,by rw [h,e]⟩

end
end Akita.BinaryCost
