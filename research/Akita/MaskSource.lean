import Akita.ReplyAddress
import Akita.CenteredLanes

/-! I0714, I0716. Honest row data and signed binary masks. -/
namespace Akita.MaskSource
open Finset EdgePair EdgeTrial RatioDirection
open RoundTie (P)
noncomputable section
variable {A I U : Type}

abbrev Site (I : Type) := I × Channel
abbrev Bits (A U I : Type) := A → U → Site I → Bool
def real (r : Sheet) := fixed r ∧ good r ∧ gains r
def h (r : I → Sheet) (p : Site I) : ℤ := code (r p.1).x (r p.1).d 1 p.2
def bit (z : Bool) : ℤ := if z then 1 else 0
def spin (z : Bool) : ℤ := 2*bit z-1
abbrev half : ℤ := 9223372036854775779
def signed (s : Site I → ℤ) (m : Bits A U I) : Masks A U I :=
  fun f u i j => half*(s (i,j)*spin (m f u (i,j)))
def unit (s : Site I → ℤ) := ∀ p, |s p|=1

/--
id: F5384
from: [I0712, I0715, I0716, F5356, F5357, E05125]
keywords: [honest row, retention condition, fixed preimage, implicit output]

Every allowed individual statement admits the actual fixed data
used by the support and product rounds.
-/
theorem make (x h : CeilingEnergy.Row) (d : ℤ) (a : EdgePacket.Sites)
    (hd : EdgeAddress.band d) (src : ∀ i, |x i|≤2^62) (ok : RetainRow.allow x h d a) :
    ∃ r : Sheet, r.x=x ∧ r.d=d ∧ r.a=a ∧ out r=EdgeCell.cast h ∧ real r := by
  obtain ⟨u,l,s,v,w,t,g,c,_⟩ := EdgePacket.encode _ _ _ _ hd src ok
  have a0 : EdgePacket.valid x d a (EdgeCell.current x d u l) := by
    unfold EdgePacket.valid
    rw [ok.1]
    exact ⟨g,ok⟩
  exact ⟨⟨x,d,u,l,s,v,w,a⟩,rfl,rfl,rfl,g,⟨hd,src,t⟩,a0,c⟩

/--
id: F5385
from: [I0516, I0714, I0716, F3471, E05135]
keywords: [signed mask, half in the base field, binary sign, integer parity]

Each sign is a signed unit and the multiplier denotes one half.
-/
theorem signs (a : Bool) : |spin a|=1 ∧ 2*(half : ZMod P)=1 := by
  constructor
  · cases a <;> decide
  · decide

variable [Fintype I]
def parity (r : I → Sheet) := (∑ p, h r p^2)%2
def shift (r : I → Sheet) : ZMod P := (half : ZMod P)*(parity r : ZMod P)
def total (r : I → Sheet) (s : Site I → ℤ) (b : Site I → Bool) :=
  ∑ p, s p*spin (b p)*h r p

/--
id: F5386
from: [I0714, I0715, I0716, F5153, F5355, E05132, E05134]
keywords: [absolute mass, squared mass, sum over rows, short projections]

Both kinds of support bounds apply simultaneously to the same
flattened collection of honest implicit outputs.
-/
theorem size (r : I → Sheet) (tr : ∀ i, real (r i)) :
    (∑ p, |h r p|)≤(Fintype.card I : ℤ)*262656 ∧
    (∑ p, h r p^2)≤(Fintype.card I : ℤ)*67371520 := by
  have b (i : I) := by
    have lo := (tr i).1.1.1
    exact CeilingEnergy.upper _ _ _ (by omega) (tr i).2.1.2.1 (tr i).2.1.2.2.1
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type (fun p => h r p^2)]
  constructor
  · have m := sum_le_sum (s:=univ) fun i _ => (b i).2
    rw [sum_const,card_univ,nsmul_eq_mul] at m
    exact m
  · have m := sum_le_sum (s:=univ) fun i _ => (b i).1
    rw [sum_const,card_univ,nsmul_eq_mul] at m
    exact m

/--
id: F5387
from: [I0516, I0714, I0716, F3471, F5385, E05135]
keywords: [common parity, signed total, short response, absolute envelope]

An integer answer exists for every sign choice and every binary
pattern. The same one-bit shift works for every slot and choice.
-/
theorem centered (r : I → Sheet) (s : Site I → ℤ) (hs : unit s) (b : Site I → Bool)
    (K : ℤ) (le : |total r s b|≤2*K) :
    ∃ y : ℤ, |y|≤K ∧ 2*y=total r s b-parity r := by
  have v (p : Site I) : |s p*spin (b p)|=1 := by rw [abs_mul,hs,(signs _).1,mul_one]
  let a (p : Site I) := (s p*spin (b p)+1)/2
  have e (i : Site I) : 2*a i-1=s i*spin (b i) := by
    have z := v i
    rw [abs_eq_max_neg] at z
    unfold a
    omega
  have dv : 2 ∣ (∑ p, h r p^2)-parity r := by unfold parity; omega
  obtain ⟨y,hy⟩ := CenteredLanes.answer _ a _ dv
  simp_rw [e] at hy
  change 2*y=total r s b-parity r at hy
  have q : 0≤parity r ∧ parity r≤1 := by unfold parity; omega
  rw [abs_le] at le
  exact ⟨y,by rw [abs_le]; omega,hy⟩

/--
id: F5388
from: [I0516, I0714, I0716, F5375, F5385, F5387, E05135]
keywords: [projected integer, field equation, sign-independent shift, adaptive mask]

The signed total gives an honest response to the exact read,
including its actual base-field shift.
-/
theorem witness (r : I → Sheet) (tr : ∀ i, real (r i))
    (s : Site I → ℤ) (hs : unit s) (m : Bits A U I) (K : ℤ)
    (f : A) (u : U) (le : |total r s (m f u)|≤2*K) :
    ∃ y : ℤ, |y|≤K ∧ (y : ZMod P)=exactRead r (signed s m f) u-shift r := by
  obtain ⟨y,hy,e⟩ := centered r s hs (m f u) K le
  have t : exactRead r (signed s m f) u=(half : ZMod P)*(total r s (m f u) : ZMod P) := by
    unfold exactRead total
    rw [Fintype.sum_prod_type]
    push_cast
    simp only [mul_sum]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    have g := congrFun (tr i).2.1.1 j
    unfold signed
    rw [g]
    simp [h,EdgeCell.cast,mul_assoc]
  refine ⟨y,hy,?_⟩
  rw [t,shift,← mul_sub,← Int.cast_sub,← e,Int.cast_mul,
    show ((2:ℤ) : ZMod P)=2 by norm_num,← mul_assoc,
    mul_comm (half : ZMod P),(signs false).2,one_mul]

end
end Akita.MaskSource
