import Akita.CountRows
import Akita.RoundTie

/-! I0257. Unrounded first maximum with a symmetric signed input clamp.
The hypotheses about the projection and all digit tests are essential. -/
namespace Akita.LastDecision
open Finset
abbrev cap : ℤ := 5120 * 2047 * 4096
def bits (d : ℕ) (b : ℕ → Bool) := Multiplicities.mass (range d) (fun j => 2^j) b

/--
id: F1664
from: [I0257, F0898]
keywords: [binary digit, finite sum, upper bound, bit plane]

Binary digits sum to a nonnegative word strictly below the next power of two. -/
theorem word (d : ℕ) (b : ℕ → Bool) : bits d b < 2^d := by
  have h : bits d b ≤ ∑ j ∈ range d, 2^j := by
    unfold bits Multiplicities.mass
    exact sum_le_sum fun j _ => by split <;> simp
  have := CountRows.budget d
  omega

/--
id: F1665
from: [I0257, F1664, F0897]
keywords: [signed activation, clamping, binary decomposition, symmetric bound]

An integer is in the symmetric clamp exactly when it can be represented
as a difference of two eleven-bit words. -/
theorem clamp (x : ℤ) :
    |x| ≤ 2047 ↔ ∃ a b, x = (bits 11 a : ℤ) - bits 11 b := by
  rw [abs_le]
  constructor
  · intro h
    refine ⟨x.toNat.testBit,(-x).toNat.testBit,?_⟩
    unfold bits
    rw [CountRows.decode 11 x.toNat (by omega),CountRows.decode 11 (-x).toNat (by omega)]
    omega
  · rintro ⟨a,b,H⟩
    have := word 11 a
    have := word 11 b
    omega

/--
id: F1666
from: [I0257, F0057]
keywords: [Maverick, vocabulary, dot product, magnitude envelope]

The signed matrix interval includes the negative endpoint of magnitude 4,096. -/
theorem logit {I : Type*} (s : Finset I) (n : s.card = 5120)
    (w x : I → ℤ) (hw : ∀ i ∈ s, |w i| ≤ 4096) (hx : ∀ i ∈ s, |x i| ≤ 2047) :
    |∑ i ∈ s, w i * x i| ≤ cap := by
  calc
    _ ≤ ∑ i ∈ s, |w i * x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (4096:ℤ) * 2047 := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (hw i hi) (hx i hi) (abs_nonneg _) (by decide)
    _ = _ := by rw [sum_const, nsmul_eq_mul,n]; rfl

def reconstruct (v : ℤ) (w i : ℕ) (g : ℕ) :=
  v - (if i < w then 1 else 0) - (if i = w then 0 else (g : ℤ))

/--
id: F1667
from: [I0257, F0638, F0058]
keywords: [field equality, modular wraparound, greedy decoding, integer gaps]

Both sides of the logit claim fit in the same unique signed interval. -/
theorem pin (z v : ℤ) (w i g : ℕ) (hz : |z| ≤ cap) (hv : |v| ≤ cap) (hg : g < 2^37)
    (h : (z : ZMod RoundTie.P) = (reconstruct v w i g : ZMod RoundTie.P)) :
    z = reconstruct v w i g := by
  apply Parity.no_wrap (M:=2^38) _ _ (by decide) h
  · unfold cap at hz
    omega
  · rw [abs_le] at hv ⊢
    unfold cap at hv
    unfold reconstruct
    split <;> split <;> omega

/--
id: F1668
from: [I0257, F0639, F1664, F1667, F0897]
keywords: [unrounded argmax, integer head, first maximum, vocabulary, tie breaking]

Given the projected logit equalities on every active row, the binary gaps
characterize the smallest ID attaining the maximum. The winner's own gap
does not occur in its equation. -/
theorem first (a : ℕ → ℤ) (w : ℕ) (v : ℤ) (hw : w < 202048)
    (ha : ∀ i < 202048, |a i| ≤ cap) (hv : |v| ≤ cap) :
    (∀ i < 202048, ∃ b, (a i : ZMod RoundTie.P) = (reconstruct v w i (bits 37 b) : ZMod RoundTie.P)) ↔
      a w = v ∧ (∀ i < 202048, a i ≤ v) ∧ ∀ i < w, a i < v := by
  constructor
  · intro ok
    have e (i : ℕ) (hi : i < 202048) : ∃ g, a i = reconstruct v w i g := by
      obtain ⟨b,h⟩ := ok i hi
      exact ⟨bits 37 b,pin _ _ _ _ _ (ha i hi) hv (word 37 b) h⟩
    refine ⟨?_,?_,?_⟩
    · obtain ⟨g,h⟩ := e w hw
      simpa [reconstruct] using h
    · intro i hi
      obtain ⟨g,h⟩ := e i hi
      unfold reconstruct at h
      split at h <;> split at h <;> omega
    · intro i hi
      obtain ⟨g,h⟩ := e i (by omega)
      simp only [reconstruct,if_pos hi,if_neg hi.ne] at h
      omega
  · rintro ⟨win,le,lt⟩ i hi
    let loss := v - (if i < w then 1 else 0) - a i
    have range : 0 ≤ loss ∧ loss < 2^37 := by
      have h := ha i hi
      rw [abs_le] at hv h
      unfold cap at hv h
      have e := le i hi
      unfold loss
      split
      · rename_i earlier
        have := lt i earlier
        omega
      · omega
    refine ⟨loss.toNat.testBit,?_⟩
    unfold bits
    rw [CountRows.decode 37 loss.toNat (by omega)]
    apply congrArg (fun v : ℤ => (v : ZMod RoundTie.P))
    simp only [reconstruct]
    by_cases hiw : i = w
    · subst i
      simp [win]
    · rw [if_neg hiw]
      unfold loss at *
      omega

/--
id: F1669
from: [I0257, E02098, F1663]
keywords: [sparse response, accumulation, signed negation, trace opening]

The uniform geometry still permits 32-bit signed response entries. -/
theorem response {I : Type*} (s : Finset I) (n : s.card ≤ 215*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    |∑ i ∈ s, x i| < 2^30 := by
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const, nsmul_eq_mul]; omega

end Akita.LastDecision
