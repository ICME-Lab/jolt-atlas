import Akita.HeadWitness
import Akita.Carrier
import Mathlib.Data.Nat.Prime.Basic

/-! I0619. A pair of authenticated words replaces the four-bit
polynomial for the dyadic band. The two branch aliases are field data. -/
namespace Akita.DyadicHead
open SharedDivisor RoundTie RootBySlacks BandCode
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F4207
from: [I0619, F0049]
keywords: [field flag, Boolean, integer representative, branch selection]

The direct flag itself needs no range word.
-/
theorem flag (x : Z) (eq : x*(x-1)=0) : ∃ s : ℤ, (s=0 ∨ s=1) ∧ (s:Z)=x := by
  rcases mul_eq_zero.mp eq with h|h
  · exact ⟨0,Or.inl rfl,by simp [h]⟩
  · exact ⟨1,Or.inr rfl,by simp [sub_eq_zero.mp h]⟩

/--
id: F4208
from: [I0619, F0058, E04414]
keywords: [power of two, positive divisor, dyadic factor, no wrap, Mersenne]

A modular product of two words checks the entire exponent alphabet.
The upper endpoint of the first incremented word is allowed.
-/
theorem powerWord (q v : ℤ) (hq : low 65536 q) (hv : low 65536 v)
    (eq : (((q+1)*v:ℤ):Z) = ((32768:ℤ):Z)) :
    ∃ k : ℕ, k ≤ 15 ∧ q = 2^k-1 := by
  have bounded : |(q+1)*v| ≤ 2^32 := by
    unfold low at hq hv
    rw [abs_of_nonneg (mul_nonneg (by omega) hv.1)]
    exact (mul_le_mul (by omega : q+1 ≤ 65536) hv.2.le hv.1 (by decide)).trans (by decide)
  have a := Parity.no_wrap bounded (by decide) (by decide) eq
  have d : (q+1).toNat ∣ (2:ℕ)^15 := by
    use v.toNat
    have e := congrArg Int.toNat a
    rw [Int.toNat_mul (by exact add_nonneg hq.1 (by decide)) hv.1] at e
    exact e.symm
  obtain ⟨k,t,z⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp d
  have e := congrArg (fun n : ℕ => (n:ℤ)) z
  simp only [Int.toNat_of_nonneg (show 0 ≤ q+1 from add_nonneg hq.1 (by decide)),Nat.cast_pow,Nat.cast_ofNat] at e
  exact ⟨k,t,by omega⟩

/--
id: F4209
from: [I0619, F0058, F4208]
keywords: [band recovery, complementary word, direct divisor, lower endpoint]

The two existing increment words rule out q=s=0. The annihilation
equation rules out a direct flag for every other factor.
-/
theorem decode (q v s r w : ℤ)
    (hq : low 65536 q) (hv : low 65536 v) (hr : low 65536 r) (hw : low 65536 w)
    (hs : s=0 ∨ s=1) (eq : (((q+1)*v:ℤ):Z) = ((32768:ℤ):Z))
    (zero : ((s*q:ℤ):Z) = 0) (width : ((2*q-1+s-r:ℤ):Z) = w) :
    state q s := by
  obtain ⟨k,top,e⟩ := powerWord _ _ hq hv eq
  unfold low at hq hv hr hw
  have f := Parity.no_wrap (M:=2^18) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) width
  refine ⟨k,top,e,?_⟩
  cases k with
  | zero =>
    norm_num [BandCode.zero] at e ⊢
    omega
  | succ k =>
    have t : 1 ≤ (2:ℤ)^k := one_le_pow₀ (by decide)
    rw [pow_succ] at e
    simp only [BandCode.zero,Nat.succ_ne_zero,if_false]
    rcases hs with h|h
    · exact h
    · rw [h,one_mul] at zero
      have same : q = 0 := Parity.no_wrap (p:=P) (M:=65536) (by rw [abs_le]; omega)
        (by decide) (by decide) (by simpa using zero)
      omega

/--
id: F4210
from: [I0619, F4148, E04414]
keywords: [dyadic exponent, complement, divisibility, full support]

All sixteen original codes have exact small witnesses, including
the two extreme complementary factors.
-/
theorem encode (q s : ℤ) (st : state q s) :
    low 65536 q ∧ (s=0 ∨ s=1) ∧ s*q=0 ∧
    ∃ v : ℤ, low 65536 v ∧ (q+1)*v=32768 := by
  obtain ⟨hq,hs,_⟩ := HeadWitness.flags _ _ st
  refine ⟨by unfold low at *; omega,hs,?_⟩
  obtain ⟨k,t,rfl,rfl⟩ := st
  refine ⟨?_,2^(15-k),?_⟩
  · interval_cases k <;> decide
  · unfold low
    interval_cases k <;> decide

def certificate (S A C L U q v b r w : ℤ) (s z : Z) : Prop :=
  low (2^32) A ∧ low (2^32) C ∧ low (2^32) L ∧ low (2^32) U ∧
  low 65536 b ∧ low 65536 r ∧ low 65536 w ∧ low 65536 q ∧ low 65536 v ∧
  s*(s-1)=0 ∧ s*q=0 ∧ s*b=0 ∧ (((q+1)*v:ℤ):Z) = ((32768:ℤ):Z) ∧
  128*((A:Z)+C)-(((q:Z)+1-s)*65535+2*(1-s))=L ∧
  ((q:Z)+1)*65535+1-s-64*((A:Z)+C)=U ∧
  2*(q:Z)-1+s-r=w ∧
  (((A+C)^2+4*A:ℤ) : Z) = ((128*S+17180:ℤ) : Z) ∧
  z=64*s*((A:Z)+C) ∧
  64*((A:Z)+C)+r=65536*(1-s)+z+(q:Z)*(2*(b:Z)+1-s)

/--
id: F4211
from: [I0619, F4207, F4209]
keywords: [field certificate, hidden scale, root slack, products, direct alias]

Recover the earlier integer witness hypotheses from thirteen word
memberships, three linear equalities and seven quadratic equations.
-/
theorem recover (S A C L U q v b r w : ℤ) (s z : Z)
    (ok : certificate S A C L U q v b r w s z) :
    ∃ i : ℤ, (i:Z)=s ∧ z=((64*i*(A+C):ℤ):Z) ∧ HeadWitness.checks S A C L U q i b r w := by
  obtain ⟨ha,hc,hl,hu,hb,hr,hw,hq,hv,bit,zero,sb,f,t,u,a,g,d,e⟩ := ok
  obtain ⟨i,hi,rfl⟩ := flag s bit
  have eq : ((2*q-1+i-r:ℤ):Z)=w := by push_cast; exact a
  have st := decode q v i r w hq hv hr hw hi f (by push_cast; exact zero) eq
  refine ⟨i,rfl,by push_cast; exact d,ha,hc,hl,hu,hb,hr,hw,st,
    by push_cast; exact t,by push_cast; exact u,g,by push_cast; exact sb,?_,eq⟩
  push_cast
  rw [d] at e
  linear_combination -e

/--
id: F4212
from: [I0619, F4150, F4210]
keywords: [completeness, dyadic guard, full head range, hidden root]

Every honest bounded root has a certificate before the rotary checks.
Neither alias needs a published value.
-/
theorem existsCert (S h : ℤ) (sq : square S h) (cap : 128*h ≤ 1+65535*32768) :
    ∃ A C L U q v b r w s z, certificate S A C L U q v b r w s z ∧ A+C=2*h := by
  obtain ⟨A,C,L,U,q,i,b,r,w,⟨ha,hc,hl,hu,hb,hr,hw,st,a,t,g,sb,f,eq⟩,e⟩ :=
    HeadWitness.complete S h sq cap
  obtain ⟨hq,hi,zero,v,hv,j⟩ := encode q i st
  refine ⟨A,C,L,U,q,v,b,r,w,(i:Z),64*(i:Z)*((A:Z)+C),?_,e⟩
  refine ⟨ha,hc,hl,hu,hb,hr,hw,hq,hv,?_,?_,?_,by rw [j],?_,?_,?_,g,rfl,?_⟩
  · rcases hi with e|e <;> simp [e]
  · have p := congrArg (fun v : ℤ => (v:Z)) zero
    simpa using p
  · push_cast at sb
    exact sb
  · push_cast at a
    exact a
  · push_cast at t
    exact t
  · push_cast at eq
    exact eq
  · push_cast at f
    linear_combination -f

def rotary (H q b r x o a l g : ℤ) (s z : Z) : Prop :=
  let d := 64*(H:Z)+r
  2*(l:Z)=2*x+(d-1+s)-2*d*o-2*(2*(b:Z)+1-s)*a ∧
  2*(g:Z)=2*((a:Z)+65536-q-1+s+s*((x:Z)-a))-z*(2*(o:Z)+1)

/--
id: F4213
from: [I0619, F0049, F4145, F4147, F4148, E04415]
keywords: [rotation, field half, signed rotary input, guard, division bias]

The two doubled identities are equivalent to the earlier modular
division and guard checks. The direct high digit cancels.
-/
theorem equations (h q i b r x o a l g : ℤ) (ph : 0 < h) (w : BandCode.row h q i b r) :
    rotary (2*h) q b r x o a l g i ((64*i*(2*h):ℤ):Z) ↔
    (RotationGuard.guard (128*h+r) q a l : Z) = (g : Z) ∧
    ((x+(128*h+r)/2-(128*h+r)*o:ℤ):Z) = (((2*b+1-i)*a+l:ℤ):Z) := by
  have nz : (2:Z) ≠ 0 := by decide
  have ⟨_,bias,flagged⟩ := outputs h q i b r ph w
  have half := congrArg (fun u : ℤ => (u:Z)) bias
  push_cast at half
  unfold rotary RotationGuard.guard
  dsimp only
  push_cast
  have equiv :
      2*(l:Z) = 2*x+(64*(2*(h:Z))+r-1+i)-2*(64*(2*(h:Z))+r)*o-2*(2*(b:Z)+1-i)*a ↔
      (x:Z)+(((128*h+r)/2:ℤ):Z)-(128*(h:Z)+r)*o = (2*(b:Z)+1-i)*a+l := by
    constructor
    · intro step
      apply mul_left_cancel₀ nz
      linear_combination half - step
    · intro step
      linear_combination half - 2*step
  rw [equiv]
  by_cases sm : 128*h+r < 65536
  · have e := flagged.mpr sm
    have st := (exactRow _ _ _ _ _ ph.le).mp w
    obtain ⟨_,rfl,rfl,rfl,rfl⟩|⟨base,_,_⟩ := st
    · rw [if_pos (show 128*h+0 < RotationGuard.B by exact sm)]
      push_cast at half ⊢
      constructor
      · rintro ⟨u,v⟩
        refine ⟨?_,u⟩
        apply mul_left_cancel₀ nz
        linear_combination -2*u + half - v
      · rintro ⟨u,v⟩
        refine ⟨v,?_⟩
        linear_combination -2*v + half - 2*u
    · have ss : r ≥ 0 := w.2.2.2.2.2.2.1
      omega
  · have ne : i ≠ 1 := mt flagged.mp sm
    have hi := (HeadWitness.flags _ _ w.1).2.1.resolve_right ne
    rw [if_neg (show ¬128*h+r < RotationGuard.B from sm),hi]
    push_cast
    constructor
    · rintro ⟨u,v⟩
      refine ⟨?_,u⟩
      apply mul_left_cancel₀ nz
      linear_combination -v
    · rintro ⟨u,v⟩
      refine ⟨v,?_⟩
      linear_combination -2*u

/--
id: F4214
from: [I0619, F4130, F4147, F4149, F4211, F4213]
keywords: [composed integer proof, hidden denominator, QK normalization, exact rotation]

Both ranges and both aliases join the very same root and source
energy. The conclusion applies to every signed input in the stated box.
-/
theorem authentic (S A C L U q v b r w x o a l g : ℤ) (s z : Z)
    (hs : low (2^53) S) (ok : certificate S A C L U q v b r w s z)
    (input : |x| ≤ 2^60) (short : |o| ≤ 32768) (ha : low 65536 a)
    (hl : low 65536 l) (hg : low 65536 g) (rot : rotary (A+C) q b r x o a l g s z) :
    ∃ h i, square S h ∧ ref h q i b r ∧ (i:Z)=s ∧ RadiusCrossing.rn x (128*h+r)=o := by
  obtain ⟨i,rfl,rfl,c⟩ := recover _ _ _ _ _ _ _ _ _ _ _ _ ok
  obtain ⟨h,ph,sq,e,m,f⟩ := HeadWitness.sound _ _ _ _ _ _ _ _ _ _ hs c
  rw [e] at rot
  have j := (equations _ _ _ _ _ _ _ _ _ _ ph m).mp rot
  exact ⟨h,i,sq,f,rfl,RotationGuard.lift _ _ _ _ _ _ _ _ (outputs _ _ _ _ _ ph m).1
    input short ha hl hg j.1 j.2⟩

/--
id: F4215
from: [I0619, F4129, F4147, F4149, F4211, F4213]
keywords: [rotary completeness, direct and interior, field equations, half up]

For any recovered scale and any numerator one can furnish both words
and the guard for the true quotient. No per-output smallness assumption
is needed in this direction.
-/
theorem realWord (S A C L U q v b r w x : ℤ) (s z : Z)
    (hs : low (2^53) S) (ok : certificate S A C L U q v b r w s z) :
    let o := RadiusCrossing.rn x (64*(A+C)+r)
    ∃ a l g, low 65536 a ∧ low 65536 l ∧ low 65536 g ∧ rotary (A+C) q b r x o a l g s z := by
  obtain ⟨i,rfl,rfl,c⟩ := recover _ _ _ _ _ _ _ _ _ _ _ _ ok
  obtain ⟨h,ph,_,e,m,_⟩ := HeadWitness.sound _ _ _ _ _ _ _ _ _ _ hs c
  dsimp only
  rw [e,show 64*(2*h)=128*h by ring]
  obtain ⟨a,l,⟨ha,hl,hg⟩,eq⟩ :=
    (RotationGuard.quotient x _ _ _ _ (outputs _ _ _ _ _ ph m).1).mpr rfl
  refine ⟨a,l,_,ha,hl,hg,(equations _ _ _ _ _ _ _ _ _ _ ph m).mpr ⟨rfl,?_⟩⟩
  rw [eq]

end Akita.DyadicHead
