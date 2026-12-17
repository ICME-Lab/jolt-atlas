import Akita.BandCode

/-! I0611. A hidden exact Q/K scale using eleven range words and
four Boolean coordinates. The input energy is a separate moment. -/
namespace Akita.HeadWitness
open BandCode RootBySlacks SharedDivisor RoundTie

def checks (S A C L U q s b r w : ℤ) : Prop :=
  low (2^32) A ∧ low (2^32) C ∧ low (2^32) L ∧ low (2^32) U ∧
  low 65536 b ∧ low 65536 r ∧ low 65536 w ∧ state q s ∧
  ((128*(A+C)-((q+1-s)*65535+2*(1-s)):ℤ) : Z) = L ∧
  (((q+1)*65535+1-s-64*(A+C):ℤ) : Z) = U ∧
  (((A+C)^2+4*A:ℤ) : Z) = ((128*S+17180:ℤ) : Z) ∧
  ((s*b:ℤ) : Z) = 0 ∧
  (((1-s)*(65536-64*(A+C))+q*(2*b+1-s):ℤ) : Z) = r ∧
  ((2*q-1+s-r:ℤ) : Z) = w

/--
id: F4148
from: [I0611, F4143, E04334]
keywords: [Boolean bits, scale selector, band cap, field root]

The exponent determines valid bounds for q and s and for
both increment words at every combination of the four bits.
-/
theorem flags (q s : ℤ) (ok : state q s) :
    low 32768 q ∧ (s=0 ∨ s=1) ∧ 0 ≤ 2*q-1+s ∧ 2*q-1+s < 65536 := by
  obtain ⟨k,limit,rfl,rfl⟩ := ok
  interval_cases k <;> unfold low <;> decide

/--
id: F4149
from: [I0611, F0058, F4140, F4141, F4145, F4148, E04337, E04338]
keywords: [hidden denominator, eleven range words, modular lift, implicit root]

The scale selected from the modular equations is an original
denominator at the exact floor root. The independent bound on S
precedes any use of normalization.
-/
theorem sound (S A C L U q s b r w : ℤ) (hs : low (2^53) S)
    (ok : checks S A C L U q s b r w) :
    ∃ h, 0 < h ∧ square S h ∧ A+C=2*h ∧ row h q s b r ∧ ref h q s b r := by
  obtain ⟨ha,hc,hl,hu,hb,hr,hw,st,leq,ueq,eq,zero,stepEq,extra⟩ := ok
  have ⟨hq,flag,_,_⟩ := flags q s st
  have ⟨win,top⟩ := band (A+C) q s L U (by unfold low at *; omega) hq flag hl hu leq ueq
  obtain ⟨h,sq,t,_⟩ := lift S A C hs ha hc top eq
  have e : A+C=2*h := by omega
  have ph : 0 < h := by
    rcases sq with ⟨hi,_,hi2⟩
    by_contra! bad
    have z : h=0 := by omega
    rw [z] at hi2
    unfold low at hs
    omega
  unfold low at hq hb hr hw
  have z : s*b=0 := by
    apply Parity.no_wrap (p:=P) (M:=65536) _ (by decide)
      (by decide) (by simpa using zero)
    rw [abs_le]
    rcases flag with rfl|rfl <;> simp
    omega
  have f := Parity.no_wrap (M:=2^18) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) extra
  have mul : 0 ≤ q*(2*b+1-s) ∧ q*(2*b+1-s) ≤ 32768*131072 :=
    ⟨mul_nonneg hq.1 (by omega),mul_le_mul hq.2.le (by omega) (by omega) (by decide)⟩
  have size : |(1-s)*(65536-64*(A+C))+q*(2*b+1-s)| ≤ 2^34 := by
    rw [abs_le]
    rcases flag with rfl|rfl <;> simp only [sub_zero,sub_self,one_mul,zero_mul,zero_add] at * <;> omega
  have j := Parity.no_wrap size (by rw [abs_le]; omega) (by decide) stepEq
  have id : row h q s b r := by
    rw [e] at win
    refine ⟨st,win,z,hb.1,hb.2,?_,hr.1,by omega⟩
    rw [← t]
    exact j.symm
  exact ⟨h,ph,sq,e,id,(exactRow _ _ _ _ _ ph.le).mp id⟩

/--
id: F4150
from: [I0611, F4139, F4142, F4146, F4148, E04337]
keywords: [complete witness, hidden divisor, square slack, direct and interior]

The arithmetic and field checks admit a witness all the way to the
top registered z. No assumption on activations being typical enters.
-/
theorem complete (S h : ℤ) (sq : square S h) (cap : 128*h ≤ 1+65535*32768) :
    ∃ A C L U q s b r w, checks S A C L U q s b r w ∧ A+C=2*h := by
  obtain ⟨A,C,ha,hc,e,z⟩ := slacks S h sq cap
  obtain ⟨q,s,b,r,st,win,j⟩ := existsRow h sq.1 cap
  have ⟨hq,hs,_,width⟩ := flags q s st
  have ⟨l,u⟩ := room (2*h) q s (by have := sq.1; omega) hq hs win
  rw [← e] at l u
  obtain ⟨zero,pb,top,f,pr,le⟩ := j
  refine ⟨A,C,128*(A+C)-((q+1-s)*65535+2*(1-s)),(q+1)*65535+1-s-64*(A+C),
    q,s,b,r,2*q-1+s-r,?_,e⟩
  refine ⟨ha,hc,l,u,⟨pb,top⟩,⟨pr,by omega⟩,by unfold low; omega,st,rfl,rfl,
    by rw [z],by rw [zero,Int.cast_zero],?_,rfl⟩
  rw [show 64*(A+C)=128*h by omega,f]

/--
id: F4151
from: [I0611, F4130, F4147, F4149]
keywords: [rotation, exact head certificate, quotient recovery, composed integer rule]

Lift a single rotary output using the same hidden row as the energy
check. A, C, b, s and r enter the actual division only affinely.
-/
theorem turn (S A C L U q s b r w x o h l g : ℤ) (hs : low (2^53) S)
    (ok : checks S A C L U q s b r w) (input : |x| ≤ 2^60) (short : |o| ≤ 32768)
    (hi : low 65536 h) (lo : low 65536 l) (gg : low 65536 g)
    (ge : (RotationGuard.guard (64*(A+C)+r) q h l : Z) = g)
    (eq : ((x+(64*(A+C)+r)/2-(64*(A+C)+r)*o:ℤ) : Z) =
      (((2*b+1-s)*h+l:ℤ) : Z)) :
    ∃ t, square S t ∧ ref t q s b r ∧ RadiusCrossing.rn x (128*t+r)=o := by
  obtain ⟨t,ph,sq,e,z,ref⟩ := sound S A C L U q s b r w hs ok
  have u : 64*(A+C)=128*t := by omega
  rw [u] at ge eq
  exact ⟨t,sq,ref,RotationGuard.lift x _ _ _ o h l g (outputs _ _ _ _ _ ph z).1
    input short hi lo gg ge eq⟩

end Akita.HeadWitness
