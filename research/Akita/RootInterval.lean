import Akita.Winner
import Mathlib.Data.Nat.Sqrt

/-! I0151. A public label for exact integer normalization.
The two authenticated distances use the same range as the byte check.
The scale is computable from the label. -/
namespace Akita.RootInterval

def root (a s : ℕ) := Nat.sqrt (a*s+4295)
def label (a s : ℕ) := root a s + s/65536
def recover (a c : ℕ) := Nat.sqrt ((a*32768)^2+a*65536*(c+1)+4295) - a*32768

/--
id: F0709
from: [I0151]
keywords: [integer square root, completing the square, radix 65536, RMSNorm]

Shifting a root by half the scaled radix gives the exact square root of the transformed public label.
-/
theorem shifted (a s : ℕ) :
    Nat.sqrt ((a*32768)^2+a*65536*(label a s+1)+4295) =
      root a s + a*32768 := by
  have lo : (root a s)^2 ≤ a*s+4295 := Nat.le_sqrt'.mp le_rfl
  have hi : a*s+4295 < (root a s+1)^2 := Nat.sqrt_lt'.mp (Nat.lt_succ_self _)
  have p := Nat.mul_le_mul_left a (show 65536*(s/65536) ≤ s by omega)
  have q := Nat.mul_le_mul_left a (show s ≤ 65536*(s/65536+1) by omega)
  unfold label
  apply Nat.le_antisymm
  · apply Nat.le_of_lt_succ
    rw [Nat.sqrt_lt']
    nlinarith
  · rw [Nat.le_sqrt']
    nlinarith

/--
id: F0710
from: [I0151, F0709]
keywords: [integer square root, reversible encoding, interval label]

One integer recovers both the original root and the quotient of the energy by 65536.
-/
theorem recoverBoth (a s : ℕ) :
    recover a (label a s) = root a s ∧
    label a s - recover a (label a s) = s/65536 := by
  unfold recover
  rw [shifted]
  unfold label
  omega

/--
id: F0711
from: [I0151, F0710]
keywords: [RMSNorm, reciprocal rounding, exact scale]

Decoding preserves the original integer multiplier including its second rounding.
-/
theorem scale (a s : ℕ) :
    let h := recover a (label a s)
    (2^31+h)/(2*h) = (2^31+root a s)/(2*root a s) := by
  simp only [(recoverBoth a s).1]

def left (h k : ℤ) := max (65536*k) ((h^2-4295+31)/32)
def right (h k : ℤ) := min (min (65536*k+65535) (((h+1)^2-4296)/32)) (2^53)

/--
id: F0712
from: [I0151]
keywords: [RMSNorm, preimage, Euclidean division, interval intersection]

The QK interval is exactly the intersection of the energy cap, quotient cell and square-root inequalities.
-/
theorem fiber (s h k : ℤ) :
    left h k ≤ s ∧ s ≤ right h k ↔
      s ≤ 2^53 ∧ k = s/65536 ∧ h^2 ≤ 32*s+4295 ∧ 32*s+4295 < (h+1)^2 := by
  unfold left right
  omega

/--
id: F0713
from: [I0151, F0710, F0712]
keywords: [completeness, QK energy, virtual distances, R16]

Both distances for an honest label are valid 16-bit keys, even when a root cell crosses a quotient boundary.
-/
theorem honest (s : ℕ) (lim : s ≤ 2^53) :
    let c := label 32 s
    let h := recover 32 c
    let k := c-h
    0 ≤ (s:ℤ)-left h k ∧ (s:ℤ)-left h k < 65536 ∧
    0 ≤ right h k-(s:ℤ) ∧ right h k-(s:ℤ) < 65536 := by
  have lo : (root 32 s)^2 ≤ 32*s+4295 := Nat.le_sqrt'.mp le_rfl
  have hi : 32*s+4295 < (root 32 s+1)^2 := Nat.sqrt_lt'.mp (Nat.lt_succ_self _)
  have l : ((root 32 s:ℕ):ℤ)^2 ≤ 32*s+4295 := by exact_mod_cast lo
  have u : 32*(s:ℤ)+4295 < ((root 32 s:ℤ)+1)^2 := by exact_mod_cast hi
  dsimp only
  rw [(recoverBoth 32 s).2,(recoverBoth 32 s).1]
  unfold left right
  omega

/--
id: F0714
from: [I0151, F0058, F0712]
keywords: [QK normalization, integer lift, R16, row energy, modular wraparound]

For a bounded energy and a nonempty interval, both field memberships force the integer quotient and root inequalities.
-/
theorem lift (s h k x y : ℤ) (box : 0 ≤ s ∧ s ≤ 2^53)
    (ok : 0 ≤ left h k ∧ left h k ≤ right h k)
    (key : 0 ≤ x ∧ x < 65536 ∧ 0 ≤ y ∧ y < 65536)
    (lower : ((s-left h k : ℤ) : ZMod RoundTie.P) = (x : ZMod RoundTie.P))
    (upper : ((right h k-s : ℤ) : ZMod RoundTie.P) = (y : ZMod RoundTie.P)) :
    k = s/65536 ∧ h^2 ≤ 32*s+4295 ∧ 32*s+4295 < (h+1)^2 := by
  have cap : right h k ≤ 2^53 := min_le_right _ _
  have e := Parity.no_wrap (M:=2^53) (by rw [abs_le];omega)
    (by rw [abs_le];omega) (by decide) lower
  have f := Parity.no_wrap (M:=2^53) (by rw [abs_le];omega)
    (by rw [abs_le];omega) (by decide) upper
  exact ((fiber s h k).mp (by omega)).2

/--
id: F0715
from: [I0151]
keywords: [interval encoding, QK energy, worst-case label size]

Every label for the full energy domain fits in 38 bits. Short encodings must handle escapes.
-/
theorem bound (s : ℕ) (lim : s ≤ 2^53) :
    label 32 s < 2^38 := by
  have h : root 32 s < 2^29+1 := Nat.sqrt_lt'.mpr (by norm_num;omega)
  unfold label
  omega

/--
id: F0716
from: [I0151, F0685]
keywords: [sum of squares, virtual range check, linear read]

The distance query uses the existing squared input term with a new coefficient and a public constant.
-/
theorem read {R : Type*} [CommRing R] (s a b l r : R) :
    a*(s-l)+b*(r-s) = (a-b)*s + (b*r-a*l) := by ring

/--
id: F0717
from: [I0151, F0708]
keywords: [product degree, Qwen3-0.6B, padding, label bytes]

Count raw bytes saved in the absence of escapes, extra product rows including padding and the new single-block degree at 1024 positions.
-/
theorem cost :
    28 * 24 * 1024 * (8-3) = 3440640 ∧
    4 * (512 * 1024) = 2097152 ∧
    242221056 + 512 * 1024 = 242745344 ∧ 242745344 < 2^28 := by norm_num

end Akita.RootInterval
