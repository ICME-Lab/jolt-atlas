import Akita.RotationGuard

/-! I0611. Recover the floor root without authenticating its bits.
The linear upper bound is checked before lifting a square. -/
namespace Akita.RootBySlacks
open SharedDivisor RoundTie
abbrev Z := ZMod P
def square (S h : ℤ) := 0 ≤ h ∧ h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2
def window (H q s : ℤ) :=
  (q+1-s)*65535+2*(1-s) ≤ 128*H ∧ 64*H ≤ (q+1)*65535+1-s

/--
id: F4138
from: [I0165, I0611, E04336]
keywords: [square slack, parity, implicit square root, RMSNorm, floor]

The unscaled slacks sum to twice an integer root. Their single
quadratic equation forces the parity, including equality at a square.
-/
theorem root (S A C : ℤ) (pa : 0 ≤ A) (pc : 0 ≤ C) :
    (A+C)^2+4*A = 128*S+17180 ↔
      ∃ h, square S h ∧ A+C=2*h ∧ A=32*S+4295-h^2 := by
  constructor
  · intro eq
    have parity : A+C = 2*((A+C)/2) := by
      by_contra h
      have odd : A+C=2*((A+C)/2)+1 := by omega
      generalize (A+C)/2=k at odd
      rw [odd] at eq
      ring_nf at eq
      omega
    let h := (A+C)/2
    have zz : A+C = 2*h := parity
    rw [zz] at eq
    have e : A=32*S+4295-h^2 := by linarith only [eq]
    exact ⟨h,⟨by omega,by linarith only [pa,e],by linarith only [pc,e,zz]⟩,zz,e⟩
  · rintro ⟨h,_,eq,e⟩
    rw [eq]
    linarith only [e]

/--
id: F4139
from: [I0611, F4138, E04336]
keywords: [square slack, two words, completeness, head energy]

The registered root ceiling makes two words per slack sufficient.
-/
theorem slacks (S h : ℤ) (sq : square S h) (top : 128*h ≤ 1+65535*32768) :
    ∃ A C : ℤ, low (2^32) A ∧ low (2^32) C ∧ A+C=2*h ∧
      (A+C)^2+4*A = 128*S+17180 := by
  obtain ⟨ph,lo,hi⟩ := sq
  let A := 32*S+4295-h^2
  have bounds : 0 ≤ A ∧ A ≤ 2*h := by
    unfold A
    constructor
    · linarith only [lo]
    · have := Int.add_one_le_of_lt hi
      linarith only [this]
  refine ⟨A,2*h-A,by unfold low; omega,by unfold low; omega,by omega,?_⟩
  unfold A
  ring

/--
id: F4140
from: [I0611, F0058, E04334, E04336]
keywords: [upper band, prior band, two limbs, modular lift, precondition]

Two pairs of unsigned limbs establish the band over integers. The
initial bounds on the root sum come from its four slack limbs alone.
-/
theorem band (H q s L U : ℤ) (hh : low (2^33) H) (hq : low 32768 q)
    (hs : s=0 ∨ s=1) (hl : low (2^32) L) (hu : low (2^32) U)
    (leq : ((128*H-((q+1-s)*65535+2*(1-s)):ℤ) : Z) = L)
    (ueq : (((q+1)*65535+1-s-64*H:ℤ) : Z) = U) :
    window H q s ∧ H < 2^25 := by
  unfold low at hh hq hl hu
  have l := Parity.no_wrap (M:=2^41) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) leq
  have u := Parity.no_wrap (M:=2^41) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) ueq
  unfold window
  omega

/--
id: F4141
from: [I0611, F0058, F4138, F4140, E04336]
keywords: [implicit floor root, signed lift, QK, hidden energy, atomic slack]

A 53-bit source energy, bounded independently, can be checked over
the base field with four slack words and the upper band. No assumption
on the proposed root being an integer precedes this lift.
-/
theorem lift (S A C : ℤ) (hs : low (2^53) S)
    (ha : low (2^32) A) (hc : low (2^32) C) (top : A+C < 2^25)
    (eq : (((A+C)^2+4*A:ℤ) : Z) = ((128*S+17180:ℤ) : Z)) :
    ∃ h, square S h ∧ 64*(A+C)=128*h ∧ A=32*S+4295-h^2 := by
  unfold low at hs ha hc
  have sq : (A+C)^2 ≤ (2^25:ℤ)^2 := pow_le_pow_left₀ (by omega) top.le 2
  have pos := sq_nonneg (A+C)
  have h := Parity.no_wrap (M:=2^61) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) eq
  obtain ⟨r,ok,e,w⟩ := (root S A C ha.1 hc.1).mp h
  exact ⟨r,ok,by omega,w⟩

/--
id: F4142
from: [I0611, E04334, E04336]
keywords: [band differences, slack completeness, direct case, two words]

When the window holds both differences are within the same two-word
capacity. The lower expression is doubled to avoid a half at q = 0.
-/
theorem room (H q s : ℤ) (ph : 0 ≤ H) (hq : low 32768 q) (hs : s=0 ∨ s=1)
    (win : window H q s) :
    low (2^32) (128*H-((q+1-s)*65535+2*(1-s))) ∧
    low (2^32) ((q+1)*65535+1-s-64*H) := by
  unfold window at win
  unfold low at *
  omega

end Akita.RootBySlacks
