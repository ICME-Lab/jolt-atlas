import Akita.EnergyWindow
import Akita.Winner

/-! I0163. The GPU assigns a single writer to each live packed cell
of each head. Upper triangular slots are reversed strict prefixes. -/
namespace Akita.PrefillWitness
open Readback Winner

variable {m : ℕ}

/--
id: F0821
from: [I0163, F0688]
keywords: [causal attention, mirror pairing, write conflicts]

The lower triangular branch and the reversed strict prefix cannot write the same packed cell.
-/
theorem unique (a b : Live m) (z : Fin m × Pos m)
    (ha : encode a = .inl z) (hb : encode b = .inl z) : a = b := by
  rw [← decodeEncode a, ← decodeEncode b, ha, hb]

/--
id: F0822
from: [I0163, F0687, F0688, F0821]
keywords: [witness generation, partial height, padding, paired writes]

A packed cell has exactly one writer if its decoded row is present, and none when its row is padded.
-/
theorem active (z : Fin m × Pos m) (rows : ℕ) :
    (∃! a : Live m, a.val.1.val < rows ∧ encode a = .inl z) ↔
      (decode (.inl z)).val.1.val < rows := by
  constructor
  · rintro ⟨a, ⟨h, e⟩, _⟩
    rwa [← e, decodeEncode]
  · intro h
    exact ⟨decode (.inl z), ⟨h, encodeDecode _⟩, fun a ha => unique a _ z ha.2 (encodeDecode _)⟩

/--
id: F0823
from: [I0163, F0698, F0699]
keywords: [selected key, maximum, strict prefix, causal mask]

Replacing the slot of the selected key with the diagonal reads a causal key other than the winner on every strict-prefix thread.
-/
theorem strict (i p j : Pos m) (hp : p ≤ i) (hj : j < i) :
    swapKey i p j = (if j = p then i else j) ∧
    swapKey i p j ≤ i ∧ swapKey i p j ≠ p := by
  refine ⟨?_, (causal i p j hp hj.le).1, ?_⟩
  · simp [swapKey, hj.ne]
  · exact mt (winner i p j).mp hj.ne

/--
id: F0824
from: [I0163, F0699]
keywords: [tied maximum, first index, parallel reduction, sentinel]

The first maximum among a union of lanes is the minimum of their first maximizing indices, including the empty-lane sentinel.
-/
theorem first (a b : Finset ℕ) (limit : ℕ) :
    ((insert limit (a ∪ b)).min' (by simp)) =
    min ((insert limit a).min' (by simp)) ((insert limit b).min' (by simp)) := by
  have h := Finset.min'_union (s₁ := insert limit a) (s₂ := insert limit b) (by simp) (by simp)
  simpa only [Finset.insert_union, Finset.union_insert, Finset.insert_idem] using h

/--
id: F0825
from: [I0163, F0655]
keywords: [integer attention, quotient, signed limb, score gap]

The quotient encoded as a centered signed limb and the remainder recover every accepted gap.
-/
theorem split (d : ℤ) (h : 0 ≤ d ∧ d < 2^32) :
    -32768 ≤ d / 65536 - 32768 ∧ d / 65536 - 32768 < 32768 ∧
    0 ≤ d%65536 ∧ d%65536 < 65536 ∧
    d = (d/65536-32768+32768)*65536 + d%65536 ∧
    d / 2^20 = d / 65536 / 16 := by omega

/--
id: F0826
from: [I0163, F0484, F0659]
keywords: [rounding slacks, exact division, negative numerator]

Reuse the exact negative floor rule to compute both slacks from the rounded result already used by the model.
-/
theorem slacks (n z : ℤ) (hz : 0 < z) :
    let a := 2*n+z
    let d := 2*z
    let o := if a < 0 then - ((-a + (d-1)) / d) else a / d
    let h := a-d*o
    let j := d-1-h
    h = a%d ∧ 0 ≤ h ∧ 0 ≤ j ∧ h+j = d-1 := by
  dsimp only
  have hd : 0 < 2*z := by omega
  rw [← ExactAttention.exactFloor _ _ hd]
  have := Int.emod_nonneg (2*n+z) (ne_of_gt hd)
  have := Int.emod_lt_of_pos (2*n+z) hd
  have := Int.mul_ediv_add_emod (2*n+z) (2*z)
  omega

/--
id: F0827
from: [I0163, F0826]
keywords: [rounding slacks, 16-bit packing, unsigned word]

Packing the two slacks in one unsigned 32-bit word is lossless only after both range checks.
-/
theorem pair (h j : ℕ) (hh : h < 65536) (hj : j < 65536) :
    let u := h + 65536*j
    u < 2^32 ∧ u%65536 = h ∧ u/65536 = j := by
  dsimp only
  omega

/--
id: F0828
from: [I0163, F0708]
keywords: [causal attention, scalar products, temporary storage, Qwen3-0.6B]

The triangular score products and full value products each have at most this many scalar slots across all heads.
-/
theorem costs :
    (28*16*1024*1025/2 : ℕ) = 235110400 ∧
    (28*16*1024*1025/2*128 : ℕ) = 30094131200 ∧
    (16*1024*1024/2*4 : ℕ) = 33554432 ∧
    (16*1024*128*4 : ℕ) = 8388608 := by decide

end Akita.PrefillWitness
