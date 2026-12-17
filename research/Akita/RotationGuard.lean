import Akita.HeadDirectory
import Akita.RadiusCrossing
import Akita.Parity

/-! I0611. Use a single complementary word for either the low
or the high check of a rotary coordinate. -/
namespace Akita.RotationGuard
open SharedDivisor RoundTie
abbrev B : ℤ := 65536

def admissible (d c q : ℤ) : Prop :=
  (0 < d ∧ d < B ∧ c = 0 ∧ q = 0) ∨
  (0 < c ∧ c ≤ B ∧ 0 ≤ q ∧ q < B ∧ d = B+c*q)
def guard (d q h l : ℤ) := if d < B then l+B-d else h+B-(q+1)
def check (d q h l : ℤ) := low B h ∧ low B l ∧ low B (guard d q h l)

/--
id: F4128
from: [I0611, F1749, E04322]
keywords: [multiplexed range, rotary division, upper bound, direct branch]

At the direct divisor the stride is zero. The high word may be
arbitrary in its signed encoding. The same complementary range slot
then checks the narrower low digit instead.
-/
theorem interval (d c q y : ℤ) (ok : admissible d c q) :
    (∃ h l, check d q h l ∧ y = c*h+l) ↔ low d y := by
  rcases ok with ⟨_,lt,e,rfl⟩|⟨cp,cb,qp,qb,rfl⟩
  · subst c
    simp only [check,guard,if_pos lt,zero_mul,zero_add,low]
    constructor
    · rintro ⟨_,_,h,rfl⟩
      omega
    · intro hy
      exact ⟨0,y,by unfold B at *; omega,rfl⟩
  have le : B ≤ B+c*q := by linarith only [mul_nonneg cp.le qp]
  rw [← IntervalStride.image B q c y qp ⟨cp,cb⟩]
  simp only [check,guard,if_neg (not_lt.mpr le),IntervalStride.enc,low]
  constructor
  · rintro ⟨h,l,a,rfl⟩
    exact ⟨h,by omega,by omega,by omega,by omega⟩
  · rintro ⟨h,a,b,u,v⟩
    exact ⟨h,y-c*h,by omega,by omega⟩

/--
id: F4129
from: [I0611, F3039, F4128]
keywords: [signed numerator, nearest integer, rotation, exact quotient]

Include the half-up bias before the split. Both branches certify
the same integer output as the nearest division.
-/
theorem quotient (x d c q o : ℤ) (ok : admissible d c q) :
    (∃ h l, check d q h l ∧ x+d/2-d*o = c*h+l) ↔ RadiusCrossing.rn x d = o := by
  have pos : 0 < d := by
    rcases ok with ⟨h,_⟩|⟨a,_,b,_,rfl⟩
    · exact h
    · have := mul_nonneg a.le b
      unfold B
      omega
  rw [interval _ _ _ _ ok,RadiusCrossing.nearest _ _ _ pos]
  unfold low
  omega

/--
id: F4130
from: [I0611, F0058, F4129]
keywords: [modular lift, low residual, signed output, field equality, rotation]

The three ordinary word tests and independent input bounds suffice
even when the high digit is unused. Guard and low equations may
arrive only modulo the base prime.
-/
theorem lift (x d c q o h l g : ℤ) (ok : admissible d c q)
    (input : |x| ≤ 2^60) (short : |o| ≤ 32768)
    (hi : low B h) (lo : low B l) (gg : low B g)
    (ge : (guard d q h l : ZMod P) = (g : ZMod P))
    (eq : ((x+d/2-d*o:ℤ) : ZMod P) = ((c*h+l:ℤ) : ZMod P)) :
    RadiusCrossing.rn x d = o := by
  have bounds : 0 < d ∧ d ≤ 2^32 ∧ 0 ≤ c ∧ c ≤ B ∧ 0 ≤ q ∧ q < B := by
    rcases ok with ⟨_,_,e,r⟩|⟨a,b,e,f,rfl⟩
    · unfold B at *
      omega
    have m := mul_le_mul b (show q ≤ 65535 by unfold B at f; omega) e (by decide : (0:ℤ) ≤ B)
    have nn := mul_nonneg a.le e
    unfold B at *
    omega
  have guardEq : guard d q h l = g := by
    apply Parity.no_wrap (M:=2^18) _ _ (by decide) ge
    · unfold guard
      unfold low B at hi lo
      unfold B at *
      rw [abs_le]
      split <;> omega
    · unfold low B at gg
      rw [abs_le]
      omega
  have cap := mul_le_mul bounds.2.2.2.1 hi.2.le hi.1 (by decide : (0:ℤ) ≤ B)
  have nz := mul_nonneg bounds.2.2.1 hi.1
  have Mag : |d*o| ≤ 2^32*32768 := by
    rw [abs_mul,abs_of_pos bounds.1]
    exact mul_le_mul bounds.2.1 short (abs_nonneg _) (by decide)
  apply (quotient _ _ _ _ _ ok).mp
  refine ⟨h,l,⟨hi,lo,guardEq.symm ▸ gg⟩,?_⟩
  apply Parity.no_wrap (M:=2^61) _ _ (by decide) eq
  · rw [abs_le] at input Mag ⊢
    omega
  · rw [abs_le]
    unfold low B at lo
    unfold B at cap
    omega

/--
id: F4131
from: [I0611, F4128, E04322]
keywords: [affine selector, range terminal, branch coefficient, rank read]

After binding the direct flag s and divisor coefficients, the
projection is affine. The direct case still reads the signed high
word with its ordinary word weight.
-/
theorem transpose {F : Type*} [CommRing F] (a b r s h l q d B : F) :
    a*h+b*l+r*(s*(l+B-d)+(1-s)*(h+B-(q+1))) =
      (a+r*(1-s))*h+(b+r*s)*l+r*(B-s*d-(1-s)*(q+1)) := by ring

end Akita.RotationGuard
