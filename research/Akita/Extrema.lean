import Akita.Inner

/-! The physical 24-bit scan certifies exact extrema of the prover's
signed source. It cannot constrain an adversary's opening. -/
namespace Akita.Extrema

def mask := (0x249249:ℕ)

/--
id: F0583
from: [I0136]
keywords: [3-bit packing, exact extrema, zero lane mask]

The low bits of a complemented horizontal OR mark exactly the lanes with digit minus four.
-/
theorem zeroLane (x : ℕ) (i : Fin 8) :
    let k := 3*i.val
    mask.testBit k = true ∧
    ((x ||| (x >>> 1) ||| (x >>> 2)).testBit k = false ↔ (x >>> k)%8 = 0) := by
  dsimp only
  refine ⟨(by decide : ∀ i : Fin 8, mask.testBit (3*i.val) = true) i, ?_⟩
  have h (z : ℕ) :
      (z.testBit 0 || z.testBit 1 || z.testBit 2) = false ↔ z%8=0 := by
    simp only [Nat.testBit_eq_decide_div_mod_eq, Bool.or_eq_false_iff,
      decide_eq_false_iff_not]
    norm_num
    omega
  rw [← h]
  simp only [Nat.testBit_or, Nat.testBit_shiftRight, Nat.add_zero]
  rw [Nat.add_comm 1, Nat.add_comm 2]

/--
id: F0584
from: [I0136]
keywords: [3-bit packing, exact extrema, top lane mask]

The low bits of a horizontal AND mark exactly the lanes with digit three.
-/
theorem topLane (x : ℕ) (i : Fin 8) :
    let k := 3*i.val
    mask.testBit k = true ∧
    ((x &&& (x >>> 1) &&& (x >>> 2)).testBit k = true ↔ (x >>> k)%8 = 7) := by
  dsimp only
  refine ⟨(zeroLane x i).1, ?_⟩
  have h (z : ℕ) :
      (z.testBit 0 && z.testBit 1 && z.testBit 2) = true ↔ z%8=7 := by
    simp only [Nat.testBit_eq_decide_div_mod_eq, Bool.and_eq_true, decide_eq_true_eq]
    norm_num
    omega
  rw [← h]
  simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.add_zero]
  rw [Nat.add_comm 1, Nat.add_comm 2]

def unpack (x : ℕ) : ℤ := (x % 8 : ℕ) - (4 : ℤ)

/--
id: F0585
from: [I0136]
keywords: [3-bit packing, exact extrema, signed decoding]

Every physical three-bit word decodes within the same interval regardless of its neighbors.
-/
theorem short (x : ℕ) :
    -4 ≤ unpack x ∧ unpack x ≤ 3 ∧
    (unpack x = -4 ↔ x%8=0) ∧ (unpack x = 3 ↔ x%8=7) := by
  unfold unpack
  omega

/--
id: F0586
from: [I0136, F0583, F0584, F0585]
keywords: [3-bit packing, exact extrema, early termination]

After both extremes are observed a surjective reindexing cannot alter the exact reach.
-/
theorem exactReach {I J : Type*} (a : I → ℕ) (π : J → I) (onto : Function.Surjective π)
    (l u : I) (lo : a l % 8 = 0) (hi : a u % 8 = 7) (n t : ℤ) :
    (∀ j, -n ≤ unpack (a (π j)) ∧ unpack (a (π j)) ≤ t) ↔ 4 ≤ n ∧ 3 ≤ t := by
  constructor
  · intro h
    obtain ⟨i, rfl'⟩ := onto l
    have x := (h i).1
    rw [rfl', (short _).2.2.1.mpr lo] at x
    obtain ⟨k, hk⟩ := onto u
    have y := (h k).2
    rw [hk, (short _).2.2.2.mpr hi] at y
    omega
  · intro b j
    have e := short (a (π j))
    omega

/--
id: F0587
from: [I0136, F0585]
keywords: [3-bit packing, exact extrema, missing endpoint]

Seeing just the lower endpoint is insufficient to determine the upper reach.
-/
theorem noUpper :
    ∃ a b : Bool → ℕ, a false = b false ∧ unpack (a false) = -4 ∧
    (∀ j, unpack (a j) ≤ 0) ∧ unpack (b true) = 3 := by
  exact ⟨fun _ => 0,fun j => if j then 7 else 0, by decide⟩

/--
id: F0588
from: [I0136]
keywords: [3-bit packing, exact extrema, gate planes]

The first ordinary low gate digit is offset by three planes and the probe counts are in three-byte words.
-/
theorem chunks :
    (3 * 2^18 / 8 : ℕ) = 98304 ∧
    3 * (2^24/8) = (6291456:ℕ) ∧
    2176*3=(6528:ℕ) ∧
    1817*3+256*3=(6219:ℕ) ∧ 804*3+9*256*3=(9324:ℕ) := by decide

end Akita.Extrema
