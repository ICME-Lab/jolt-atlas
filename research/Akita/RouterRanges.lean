import Akita.LastDecision
import Akita.RotatedRead

/-! I0258. Consequences of the 17-bit memberships and local identities.
No independent range guarantee for signed PCS coefficients is assumed. -/
namespace Akita.RouterRanges
open RoundTie

def small (a : ℤ) := 0 ≤ a ∧ a < 131072

/--
id: F1670
from: [I0258, F0058]
keywords: [complementary range, lifted word, modular wraparound]

Two keys with a prescribed small sum pin both integer endpoints.
Use the first key minus the lower offset as the lift of the field value. -/
theorem pair (a b r : ℤ) (ha : small a) (hb : small b) (hr : small r)
    (h : ((a+b : ℤ) : ZMod P) = (r : ZMod P)) : a + b = r ∧ 0 ≤ a ∧ a ≤ r := by
  unfold small at *
  have e := Parity.no_wrap (M:=262144) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) h
  omega

def sat (y : ℤ) := min 2047 (max (-2047) y)

/--
id: F1671
from: [I0258, F0058]
keywords: [saturation, clipped router, signed absolute distance, quadratic identities]

The sign of the distance selects the clip endpoint when the difference is nonzero.
All inequalities concern lifts of values authenticated by the range check. -/
theorem clipped (y k d : ℤ) (hy : -32768 ≤ y ∧ y ≤ 32767) (hk : |k| ≤ 2047)
    (hd : small d)
    (e : ((d*d : ℤ) : ZMod P) = (((y-k)*(y-k) : ℤ) : ZMod P))
    (f : ((2047*d : ℤ) : ZMod P) = ((k*(y-k) : ℤ) : ZMod P)) :
    k = sat y ∧ d = |y-k| := by
  unfold small at hd
  have a : |d| ≤ 131072 := by rw [abs_le]; omega
  have b : |y-k| ≤ 131072 := by rw [abs_le] at hk ⊢; omega
  have c : |k| ≤ 131072 := by omega
  have eq := Parity.no_wrap (M:=131072*131072)
    (by rw [abs_mul]; exact mul_le_mul a a (abs_nonneg _) (by decide))
    (by rw [abs_mul]; exact mul_le_mul b b (abs_nonneg _) (by decide)) (by decide) e
  have val := Parity.no_wrap (M:=131072*131072)
    (by rw [abs_le]; omega)
    (by rw [abs_mul]; exact mul_le_mul c b (abs_nonneg _) (by decide)) (by decide) f
  have h : (d-(y-k))*(d+(y-k)) = 0 := by nlinarith
  rw [abs_le] at hk
  unfold sat
  rcases lt_trichotomy (y-k) 0 with neg | zero | pos
  · rw [abs_of_neg neg]
    have t := mul_eq_zero.mp h
    have ed : d = -(y-k) := by omega
    have : (k+2047)*(y-k) = 0 := by rw [ed] at val; nlinarith
    rcases mul_eq_zero.mp this with a | a <;> omega
  · have := mul_eq_zero.mp h
    rw [zero,abs_zero]
    omega
  · rw [abs_of_pos pos]
    have t := mul_eq_zero.mp h
    have ed : d = y-k := by omega
    have : (k-2047)*(y-k) = 0 := by rw [ed] at val; nlinarith
    rcases mul_eq_zero.mp this with a | a <;> omega

/--
id: F1672
from: [I0258]
keywords: [router quotient, low bits, signed score, saturation]

The high and low parts reconstruct the clipped score without imposing monotonicity. -/
theorem score (y l : ℤ) (hy : -32768 ≤ y ∧ y ≤ 32767) (hl : 0 ≤ l ∧ l ≤ 7) :
    let w := 8*y+l
    w/8 = y ∧ w%8 = l ∧ |w| ≤ 262144 ∧ -16376 ≤ 8*sat y+l ∧ 8*sat y+l ≤ 16383 := by
  dsimp [sat]
  rw [abs_le]
  omega

/--
id: F1673
from: [I0258, F0058]
keywords: [normalized low word, integer router, rounding, low digit divisibility]

The normalized residual is a multiple of the lift. The four cases cover
the observed shift counts 10 through 13, including ties on either sign. -/
theorem raw (a w b : ℤ) (ha : |a| ≤ 42928701440) (hw : |w| ≤ 262144) (hb : small b)
    (h t : ℤ) (cfg : h = 512 ∧ t = 128 ∨ h = 1024 ∧ t = 64 ∨
                          h = 2048 ∧ t = 32 ∨ h = 4096 ∧ t = 16)
    (e : ((t*(a+h) : ℤ) : ZMod P) = ((131072*w+b : ℤ) : ZMod P)) :
    (a+h)/(2*h) = w ∧ t ∣ b := by
  rw [abs_le] at ha hw
  unfold small at hb
  have z := Parity.no_wrap (M:=2^44)
    (by rw [abs_le]; rcases cfg with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;> omega)
    (by rw [abs_le]; omega) (by decide) e
  rcases cfg with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;> omega

/--
id: F1674
from: [I0258, F0058]
keywords: [first maximum, selected equality, tie breaking, strict prefix]

The selected row needs its own equality even when every gap belongs to the range. -/
theorem winner (a : ℕ → ℤ) (w : ℕ) (v : ℤ)
    (hw : w < 128) (ha : ∀ i < 128, -16376 ≤ a i ∧ a i ≤ 16383)
    (hv : -16376 ≤ v ∧ v ≤ 16383)
    (sel : (a w : ZMod P) = (v : ZMod P))
    (gap : ∀ i < 128, ∃ g : ℤ, small g ∧
      ((v - a i - (if i < w then 1 else 0) : ℤ) : ZMod P) = (g : ZMod P)) :
    a w = v ∧ (∀ i < 128, a i ≤ v) ∧ ∀ i < w, a i < v := by
  have e (i : ℕ) (hi : i < 128) : a i + (if i < w then 1 else 0) ≤ v := by
    obtain ⟨g,b,p⟩ := gap i hi
    unfold small at b
    have := ha i hi
    have z := Parity.no_wrap (M:=131072) (by rw [abs_le]; split <;> omega)
      (by rw [abs_le]; omega) (by decide) p
    omega
  refine ⟨?_,?_,?_⟩
  · have := ha w hw
    apply Parity.no_wrap (M:=16384) _ _ (by decide) sel <;> rw [abs_le] <;> omega
  · intro i hi
    have := e i hi
    split at this <;> omega
  · intro i hi
    have h := e i (by omega)
    rw [if_pos hi] at h
    omega

/--
id: F1675
from: [I0258, F0058]
keywords: [sigmoid, router scale, scaled activation, negative ties, modular lift]

Given the normalized input, two 17-bit keys recover the exact rounded
scaled input. The initial upper bound on x is only 129,024. -/
theorem scaled (m c x b : ℤ) (hm : |m| ≤ 2047) (hc : 0 ≤ c ∧ c ≤ 65536)
    (hx : small (x+2047)) (hb : small b)
    (e : ((2*(c*m + 32768 - 65536*x) : ℤ) : ZMod P) = (b : ZMod P)) :
    x = (c*m+32768)/65536 ∧ |x| ≤ 2047 ∧ 2 ∣ b := by
  have u : |c*m| ≤ 65536*2047 := by
    rw [abs_mul]
    exact mul_le_mul (abs_le.mpr ⟨by omega, by omega⟩) hm (abs_nonneg _) (by decide)
  rw [abs_le] at u
  unfold small at hx hb
  have h := Parity.no_wrap (M:=2^35) (by rw [abs_le]; omega)
    (by rw [abs_le]; omega) (by decide) e
  rw [abs_le]
  omega

/--
id: F1676
from: [I0258]
keywords: [padding reuse, normalized lookup, scalar correction, cancellation]

Changing both the normalized leaf and the high contribution by the same
amount leaves the projected matrix identity invariant. -/
theorem replace {F : Type*} [CommRing F] (c a v z key t : F) :
    (c + v * ((z - key) * t - t)) - (a + v * ((z - key) * t - t)) = c - a := by
  ring

end Akita.RouterRanges
