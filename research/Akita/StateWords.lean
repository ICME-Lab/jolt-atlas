import Akita.ChannelCut
import Akita.Retained
import Akita.Residue

/-! I0161. Separate the four range leaves, the full state arithmetic
and the low words required by the signed Akita opening. -/
namespace Akita.StateWords
open Finset LowProjection Retained

/--
id: F0801
from: [I0161, F0624]
keywords: [signed residual, high correction, unique representation]

A centered low word and the signed correction give a unique split even for a negative integer.
-/
theorem unique (l h : ℤ) (hl : -32768 ≤ l ∧ l < 32768) :
    low (l + 65536*h) = l ∧ high (l + 65536*h) = h := by
  unfold low high
  omega

/--
id: F0802
from: [I0161, F0626, F0797]
keywords: [sparse correction, packed address, residual stream]

Within the supported height a residual correction uses the low eight bits for h+128 and at most twenty bits for the position.
-/
theorem address (i : ℕ) (h : ℤ) (hi : i < 1024*1024) (hh : |h| ≤ 127) :
    let w := 256*i + (h + 128).toNat
    w < 2^28 ∧ w / 256 = i ∧ (w%256:ℕ) - (128:ℤ) = h := by
  rw [abs_le] at hh
  dsimp only
  omega

def leaves (x y a q g : ℤ) :=
  (low x + 32768, low y + 32768, low a + 32768, 256 * (Residue.raw x g q % 256))

/--
id: F0803
from: [I0161, F0677]
keywords: [R16, signed blocks, product tree, normalization remainder]

All four residual product leaves can be generated using signed low words, including the biased numerator modulo 256.
-/
theorem product (x y a q g : ℤ) :
    leaves x y a q g =
    (low x + 32768, low y + 32768, low a + 32768, 256 * ((low x * q * g) % 256)) := by
  have eq : Residue.raw x g q =
      low x * q * g + 256 * (256 * high x * q * g + 32768) := by
    unfold Residue.raw low
    ring
  unfold leaves
  rw [eq, Int.add_mul_emod_self_left]

variable {F I : Type*} [Field F]

/--
id: F0804
from: [I0161, F0406]
keywords: [channel fold, sparse correction, affine interpolation]

The two physical planes of low and high parts give the original endpoint, trial and folded evaluations at every choice.
-/
theorem pair (a b h k r : F) :
    mix r (a + 65536*h) (b + 65536*k) = mix r a b + 65536 * mix r h k := by
  unfold mix
  ring

/--
id: F0805
from: [I0161, F0804]
keywords: [residual energy, sum of squares, cross term]

The energy correction must contain the cross term even if both high corrections agree.
-/
theorem energy (a b h k r : F) :
    (mix r (a + 65536*h) (b + 65536*k))^2 =
      (mix r a b)^2 + 65536 * mix r h k * (2 * mix r a b + 65536 * mix r h k) := by
  rw [pair]
  ring

/--
id: F0806
from: [I0161, F0805]
keywords: [quadratic correction, energy, counterexample]

Adding only the energy of the high part fails even for a constant channel pair.
-/
theorem counterexample :
    (mix (2:ℚ) (1 + 65536) (1 + 65536))^2 ≠ (mix (2:ℚ) 1 1)^2 + 65536^2 := by
  norm_num [mix]

/--
id: F0807
from: [I0161, F0630]
keywords: [Akita opening, signed words, sparse projection]

Subtracting the sparse correction from a full terminal evaluation exposes exactly the committed low plane.
-/
theorem terminal (s : Finset I) (x : I → ℤ) (r : I → F) :
    (∑ i ∈ s, (x i : F) * r i) -
    65536 * (∑ i ∈ s with high (x i) ≠ 0, (high (x i) : F) * r i) =
    ∑ i ∈ s, (low (x i) : F) * r i := by
  rw [Retained.field, add_sub_cancel_right]

/--
id: F0808
from: [I0161, O0017]
keywords: [shared storage, residual stream, memory footprint]

Retaining three signed i16 planes replaces a simultaneous i32 triple array and three i16 planes.
-/
theorem bytes (t : ℕ) :
    57*1024*t*3*(4+2) = 57*1024*t*3*2 + 700416*t ∧
    (57*1024*1024*3*2 : ℕ) = 358612992 ∧ (700416*1024 : ℕ) = 717225984 := by
  omega

end Akita.StateWords
