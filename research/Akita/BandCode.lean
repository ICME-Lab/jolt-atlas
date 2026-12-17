import Akita.RootBySlacks

/-! I0611. Recover the original shaped head divisor at every
boundary. The dyadic exponent is used only in this proof. -/
namespace Akita.BandCode
open SharedDivisor RootBySlacks MassGrid RoundTie
def power (a b c d : ℤ) := (1+a)*(1+3*b)*(1+15*c)*(1+255*d)-1
def direct (a b c d : ℤ) := (1-a)*(1-b)*(1-c)*(1-d)
def zero (k : ℕ) : ℤ := if k=0 then 1 else 0
def bits (a b c d : ℤ) := (a=0 ∨ a=1) ∧ (b=0 ∨ b=1) ∧ (c=0 ∨ c=1) ∧ (d=0 ∨ d=1)
def state (q s : ℤ) := ∃ k : ℕ, k ≤ 15 ∧ q=2^k-1 ∧ s=zero k
def step (h q s b r : ℤ) :=
  s*b=0 ∧ 0 ≤ b ∧ b < 65536 ∧
  r=(1-s)*(65536-128*h)+q*(2*b+1-s) ∧ 0 ≤ r ∧ r ≤ 2*q-1+s
def row (h q s b r : ℤ) := state q s ∧ window (2*h) q s ∧ step h q s b r
def ref (h q s b r : ℤ) :=
  (128*h < 65536 ∧ q=0 ∧ s=1 ∧ b=0 ∧ r=0) ∨
  (65536 ≤ 128*h ∧ s=0 ∧ ∃ i : ℕ, i ≤ 14 ∧ bandFits (128*h) (2^i) ∧
    q=2*2^i-1 ∧ b=code (128*h) q ∧ 128*h+r=65536+(2*b+1)*q)

/--
id: F4143
from: [I0611, E04334]
keywords: [four bits, hidden exponent, dyadic scale, direct flag]

Four Boolean coordinates suffice for the exponent and branch.
The formulas are polynomials of degree at most four.
-/
theorem powers (q s : ℤ) :
    state q s ↔ ∃ a b c d, bits a b c d ∧ q=power a b c d ∧ s=direct a b c d := by
  constructor
  · rintro ⟨k,h,rfl,rfl⟩
    refine ⟨↑(k%2),↑(k/2%2),↑(k/4%2),↑(k/8%2),?_⟩
    interval_cases k <;> unfold bits <;> decide
  · rintro ⟨a,b,c,d,⟨ha,hb,hc,hd⟩,rfl,rfl⟩
    refine ⟨(a+2*b+4*c+8*d).toNat,?_⟩
    rcases ha with rfl|rfl <;> rcases hb with rfl|rfl <;>
      rcases hc with rfl|rfl <;> rcases hd with rfl|rfl <;> decide

/--
id: F4144
from: [I0611, I0414, F2751, E04334]
keywords: [first divisor, odd endpoint, boundary inclusion, band test]

For the first interior band equality at z=65536 is intentional.
At later bands an odd endpoint cannot equal the even z.
-/
theorem inside (h : ℤ) (i : ℕ) :
    window (2*h) (2*2^i-1) 0 ↔ 65536 ≤ 128*h ∧ bandFits (128*h) (2^i) := by
  unfold window bandFits
  cases i with
  | zero => norm_num; omega
  | succ i =>
    rw [pow_succ]
    have := one_le_pow₀ (n:=i) (by decide : (1:ℤ) ≤ 2)
    omega

/--
id: F4145
from: [I0611, F2752, F4144, E04334]
keywords: [native divisor, exact quotient, hidden stride, odd grid, upper slack]

The interval and offset tests define exactly the original branches.
Neither the lower transition nor the last band needs an escape.
-/
theorem exactRow (h q s b r : ℤ) (hh : 0 ≤ h) :
    row h q s b r ↔ ref h q s b r := by
  constructor
  · rintro ⟨⟨k,hk,rfl,rfl⟩,w,a⟩
    cases k with
    | zero =>
      left
      norm_num [step,zero,window] at w a ⊢
      omega
    | succ i =>
      have z : zero (i+1)=0 := by simp [zero]
      have y : (2:ℤ)^(i+1)=2*2^i := by rw [pow_succ,mul_comm]
      rw [z,y] at w a ⊢
      obtain ⟨base,fits⟩ := (inside h i).mp w
      have m : 1 ≤ (2:ℤ)^i := one_le_pow₀ (by decide)
      have t : 1 ≤ 2*(2:ℤ)^i-1 := by omega
      let q := 2*(2:ℤ)^i-1
      have top : 128*h ≤ 65536+65535*q := by unfold q; have := fits.2; omega
      change step h q 0 b r at a
      have e : r=65536+(2*b+1)*q-128*h := by rw [a.2.2.2.1]; ring
      have lo := a.2.2.2.2
      have cut : b < 32768 := by
        by_contra! big
        have c := mul_le_mul_of_nonneg_right (show 65537 ≤ 2*b+1 by omega)
          (show 0 ≤ q from le_trans (by decide) t)
        linarith only [c,top,lo.2,e]
      exact Or.inr ⟨base,rfl,i,by omega,fits,rfl,(canonical _ q _ base t top).mp
        ⟨a.2.1,cut,by unfold low; omega⟩,by change 128*h+r=65536+(2*b+1)*q; omega⟩
  · rintro (⟨lt,rfl,rfl,rfl,rfl⟩|⟨base,rfl,i,hi,fit,rfl,eq,d⟩)
    · refine ⟨⟨0,by decide⟩,?_,by norm_num [step]⟩
      unfold window
      omega
    · have m : 1 ≤ (2:ℤ)^i := one_le_pow₀ (by decide)
      have t : 1 ≤ 2*(2:ℤ)^i-1 := by omega
      have upper := fit.2
      have top : 128*h ≤ 65536+65535*(2*(2:ℤ)^i-1) := by omega
      have small := (canonical _ _ _ base t top).mpr eq
      refine ⟨⟨i+1,by omega,by rw [pow_succ,mul_comm],by simp [zero]⟩,
        (inside h i).mpr ⟨base,fit⟩,?_⟩
      unfold low at small
      refine ⟨by ring,by omega,by omega,?_,by omega⟩
      linear_combination d

/--
id: F4146
from: [I0611, F2800, F4145]
keywords: [shaped divisor, complete witness, enabled band, direct division]

The registered upper endpoint suffices for existence, including zero
energy at the stabilizer floor.
-/
theorem existsRow (h : ℤ) (ph : 0 ≤ h) (top : 128*h ≤ 1+65535*32768) :
    ∃ q s b r, row h q s b r := by
  rcases lt_or_ge (128*h) 65536 with t|t
  · exact ⟨0,1,0,0,(exactRow _ _ _ _ _ ph).mpr (Or.inl ⟨t,rfl,rfl,rfl,rfl⟩)⟩
  obtain ⟨i,hi,a⟩ := RootGrid.cover (128*h) top
  let q := 2*(2:ℤ)^i-1
  let b := code (128*h) q
  exact ⟨q,0,b,65536+(2*b+1)*q-128*h,(exactRow _ _ _ _ _ ph).mpr
    (Or.inr ⟨t,rfl,i,hi,a,rfl,rfl,by ring⟩)⟩

/--
id: F4147
from: [I0611, F2752, F4129, F4145, E04334]
keywords: [affine bias, rotation guard, short stride, unused high word]

The interval check needs only the divisor, stride, q and half bias.
The division by two in the field uses this exact parity identity.
-/
theorem outputs (h q s b r : ℤ) (ph : 0 < h) (w : row h q s b r) :
    RotationGuard.admissible (128*h+r) (2*b+1-s) q ∧
    2*((128*h+r)/2)=128*h+r-1+s ∧ (s=1 ↔ 128*h+r < 65536) := by
  rcases (exactRow _ _ _ _ _ ph.le).mp w with
    ⟨t,rfl,rfl,rfl,rfl⟩|⟨base,rfl,i,hi,f,rfl,eq,d⟩
  · unfold RotationGuard.admissible RotationGuard.B
    omega
  · have m : 1 ≤ (2:ℤ)^i := one_le_pow₀ (by decide)
    have u : (2:ℤ)^i ≤ 16384 := pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) hi
    have t : 1 ≤ 2*(2:ℤ)^i-1 := by omega
    have upper := f.2
    have top : 128*h ≤ 65536+65535*(2*(2:ℤ)^i-1) := by omega
    have small := (canonical _ _ _ base t top).mpr eq
    have high := w.2.2.2.2.2.2.1
    refine ⟨Or.inr ⟨by omega,by unfold RotationGuard.B; omega,by omega,
      by unfold RotationGuard.B; omega,by simpa only [sub_zero] using d⟩,?_,by omega⟩
    rw [d]
    ring_nf
    omega

end Akita.BandCode
