import Akita.WarpGrid

/-! I0199. Restore from short words and immediately produce the next
weighted message, with or without a stored intermediate. -/
namespace Akita.ShortRebuild
open Finset LowProjection TreeEndpoints WeightedRound
variable {I F : Type*} [Field F]

abbrev base : ℕ := 2^32

def low (x : ℕ) := x % base
def high (x : ℕ) := x / base

def coord (s : Finset I) (w a : I → ℕ) := ∑ i ∈ s, w i * a i

/--
id: F1292
from: [I0199]
keywords: [radix, short dot, integer decomposition]

Splitting each weight into two 32-bit limbs commutes with the natural-number dot product.
-/
theorem split (s : Finset I) (w a : I → ℕ) :
    coord s w a = coord s (low ∘ w) a + base * coord s (high ∘ w) a := by
  unfold coord
  rw [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [Function.comp_apply, low, high, ← mul_assoc, ← add_mul, Nat.mod_add_div]

/--
id: F1293
from: [I0199]
keywords: [CUDA, unsigned accumulator, magnitude bound]

At most sixteen unsigned 32-by-16-bit products sum to less than 2⁵².
-/
theorem cap (s : Finset I) (l a : I → ℕ) (count : s.card ≤ 16)
    (hl : ∀ i ∈ s, l i < base) (ha : ∀ i ∈ s, a i < 2^16) :
    coord s l a < 2^52 := by
  calc
    _ ≤ ∑ _i ∈ s, (base-1)*(2^16-1) := by
      refine sum_le_sum fun i hi => Nat.mul_le_mul ?_ ?_
      · have := hl i hi
        omega
      · have := ha i hi
        omega
    _ = s.card * ((base-1)*(2^16-1)) := by simp
    _ ≤ 16 * ((base-1)*(2^16-1)) := Nat.mul_le_mul_right _ count
    _ < 2^52 := by decide

/--
id: F1294
from: [I0199, F1293]
keywords: [radix, 64-bit coefficient, delayed reduction]

Both halves of the short coordinate dot satisfy the bound for every 64-bit input weight.
-/
theorem both (s : Finset I) (w a : I → ℕ) (count : s.card ≤ 16)
    (hw : ∀ i ∈ s, w i < 2^64) (ha : ∀ i ∈ s, a i < 2^16) :
    coord s (low ∘ w) a < 2^52 ∧ coord s (high ∘ w) a < 2^52 := by
  refine ⟨cap s _ _ count (fun _ _ => Nat.mod_lt _ (by decide : 0 < base)) ha,
    cap s _ _ count ?_ ha⟩
  intro i hi
  have := hw i hi
  change w i / 2^32 < 2^32
  omega

def lower (l h : ℕ) := l + 59 * high h
def upper (h : ℕ) := base * low h

/--
id: F1295
from: [I0199]
keywords: [pseudo-Mersenne prime, canonical residue, reduction]

After the high carry is replaced by 59 times its value, each addend is strictly below the Akita prime.
-/
theorem canonical (l h : ℕ) (hl : l < 2^52) (hh : h < 2^52) :
    lower l h < 2^53 ∧ lower l h < RoundTie.P ∧ upper h < RoundTie.P := by
  unfold lower upper high low base RoundTie.P
  omega

/--
id: F1296
from: [I0199]
keywords: [radix, high carry, pseudo-Mersenne prime]

The full dot differs from the sum of its reconstructed addends by an explicit multiple of the prime.
-/
theorem replaceHigh (l h : ℕ) :
    l + base*h = (lower l h + upper h) + RoundTie.P * high h := by
  unfold lower upper high low base RoundTie.P
  omega

-- Both additions here are machine-word additions with discard of carry.
def plus (a b : ℕ) :=
  let s := (a+b)%2^64
  let c := (s+59)%2^64
  if s < a ∨ c < s then c else s

/--
id: F1297
from: [I0199]
keywords: [fp64, carry, modular addition]

With two canonical inputs the wrapped addition and its carry test give the canonical residue.
-/
theorem correction (a b : ℕ) (ha : a < RoundTie.P) (hb : b < RoundTie.P) :
    plus a b = (a+b)%RoundTie.P := by
  unfold plus RoundTie.P at *
  dsimp only
  by_cases carry : a+b < 2^64
  · rw [Nat.mod_eq_of_lt carry]
    by_cases reject : a+b < 18446744073709551557
    · rw [Nat.mod_eq_of_lt (show a+b+59 < 2^64 by omega), Nat.mod_eq_of_lt reject]
      split <;> omega
    · rw [Nat.mod_eq_sub_mod (show 2^64 ≤ a+b+59 by omega),
        Nat.mod_eq_of_lt (show a+b+59-2^64 < 2^64 by omega),
        Nat.mod_eq_sub_mod (show 18446744073709551557 ≤ a+b by omega),
        Nat.mod_eq_of_lt (show a+b-18446744073709551557 < 18446744073709551557 by omega)]
      split <;> omega
  · rw [Nat.mod_eq_sub_mod (show 2^64 ≤ a+b by omega),
      Nat.mod_eq_of_lt (show a+b-2^64 < 2^64 by omega),
      Nat.mod_eq_of_lt (show a+b-2^64+59 < 2^64 by omega),
      Nat.mod_eq_sub_mod (show 18446744073709551557 ≤ a+b by omega),
      Nat.mod_eq_of_lt (show a+b-18446744073709551557 < 18446744073709551557 by omega)]
    split <;> omega

/--
id: F1298
from: [I0199, F1292, F1294, F1295, F1296, F1297]
keywords: [radix, unsigned accumulation, short restoration]

Two short limb dots and a corrected addition recover the complete integer dot modulo the Akita prime.
-/
theorem reduceCoord (s : Finset I) (w a : I → ℕ) (count : s.card ≤ 16)
    (hw : ∀ i ∈ s, w i < 2^64) (ha : ∀ i ∈ s, a i < 2^16) :
    let l := coord s (low ∘ w) a
    let h := coord s (high ∘ w) a
    plus (lower l h) (upper h) = coord s w a % RoundTie.P := by
  obtain ⟨hl,hh⟩ := both s w a count hw ha
  obtain ⟨_,h₀,h₁⟩ := canonical _ _ hl hh
  dsimp only
  rw [correction _ _ h₀ h₁, split s w a, replaceHigh, Nat.add_mul_mod_self_left]

/--
id: F1299
from: [I0199, F1298]
keywords: [prime field, ZMod, mixed precision]

Casting the computed residue agrees with summing the coordinate products in the prime field.
-/
theorem castCoord (s : Finset I) (w a : I → ℕ) (count : s.card ≤ 16)
    (hw : ∀ i ∈ s, w i < 2^64) (ha : ∀ i ∈ s, a i < 2^16) :
    let l := coord s (low ∘ w) a
    let h := coord s (high ∘ w) a
    (plus (lower l h) (upper h) : ZMod RoundTie.P) =
      ∑ i ∈ s, (w i : ZMod RoundTie.P) * (a i : ZMod RoundTie.P) := by
  dsimp only
  rw [reduceCoord s w a count hw ha, ZMod.natCast_mod]
  simp [coord]

variable [DecidableEq F]

def selected (x a b : F) := if x = 0 then b else a
def delta (x c e : F) := if x = 0 then e-c else (c-e)/x

/--
id: F1300
from: [I0199]
keywords: [weighted sumcheck, endpoint recovery, zero coordinate]

The old Boolean average and the chosen endpoint recover the difference, including when the left endpoint has full weight.
-/
theorem recover (x a b : F) :
    delta x ((1-x)*a+x*b) (selected x a b) = b-a := by
  by_cases h : x = 0
  · simp [delta, selected, h]
  · simp only [delta, selected, if_neg h]
    exact (div_eq_iff h).mpr (by ring)

/--
id: F1301
from: [I0199]
keywords: [sumcheck, split equality, endpoint choice]

A common endpoint choice can be applied inside a weighted sum.
-/
theorem selectSum (s : Finset I) (w a b : I → F) (x : F) :
    (∑ i ∈ s, w i * selected x (a i) (b i)) =
      selected x (∑ i ∈ s, w i * a i) (∑ i ∈ s, w i * b i) := by
  by_cases h : x = 0 <;> simp [selected, h]

/--
id: F1302
from: [I0199, F1300, F1301, F0734]
keywords: [sumcheck, fused reduction, curvature]

One selected product and one product of differences per group give the exact next weighted update for a correct old claim.
-/
theorem consume (s : Finset I) (w a b c d : I → F) (x claim r : F)
    (hc : claim = (1-x)*(∑ i ∈ s, w i*(a i*b i))+x*(∑ i ∈ s, w i*(c i*d i))) :
    update x claim
      (delta x claim (∑ i ∈ s, w i * selected x (a i*b i) (c i*d i)))
      (∑ i ∈ s, w i*((c i-a i)*(d i-b i))) r =
      ∑ i ∈ s, w i * (mix r (a i) (c i) * mix r (b i) (d i)) := by
  rw [hc, selectSum s w (fun i => a i*b i) (fun i => c i*d i), recover]
  exact scalarRound s w a b c d _ _ x r rfl rfl

omit [DecidableEq F] in
/--
id: F1303
from: [I0199]
keywords: [replay, reconstruction, tensor weights]

With a common shift, extending the dot weights by the fourth challenge gives the same result as folding two restored values.
-/
theorem rebuild (s : Finset I) (w a b : I → F) (z r : F) :
    mix r (z-∑ i ∈ s, w i*a i) (z-∑ i ∈ s, w i*b i) =
      z - ((∑ i ∈ s, ((1-r)*w i)*a i) + ∑ i ∈ s, (r*w i)*b i) := by
  simp only [mul_assoc, ← mul_sum, mix]
  ring

omit [DecidableEq F] in
/--
id: F1304
from: [I0199]
keywords: [segment boundary, shift correction]

The omitted term when moving one shift past a boundary is the interpolation parameter times the change in shift.
-/
theorem twoShifts (r z t a b : F) :
    mix r (z-a) (t-b) = z - ((1-r)*a+r*b) + r*(t-z) := by
  unfold mix
  ring

omit [DecidableEq F] in
/--
id: F1305
from: [I0199, F1304]
keywords: [counterexample, common shift, segment boundary]

An uncorrected single shift fails across different segments at every nonzero interpolation parameter.
-/
theorem crossing (r z t a b : F) (hr : r ≠ 0) (ht : t ≠ z) :
    mix r (z-a) (t-b) ≠ z - ((1-r)*a+r*b) := by
  rw [twoShifts]
  exact fun h => (mul_ne_zero hr (sub_ne_zero.mpr ht)) (add_left_cancel (h.trans (add_zero _).symm))

/--
id: F1306
from: [I0199]
keywords: [indexing, CUDA, shift alignment]

Thirty-two consecutive words aligned to 32 cannot cross an 8,192-word block boundary.
-/
theorem runs (k j : ℕ) (hj : j < 32) :
    (32*k+j)/8192 = k/256 := by omega

/--
id: F1307
from: [I0199]
keywords: [logical traffic, replay, short witness]

At the fourth draw a 16-bit input and the restored eighth-size extension table have the same byte length. Replaying length-sixteen dots visits as many short coefficients as the length-eight pass.
-/
theorem bytes (k : ℕ) :
    let n := 32*k
    2*n = 16*(n/8) ∧ 2*n = 4*16*k ∧ 16*(n/16) = n ∧
    2*(n/8)*8 = 2*(n/16)*16 := by
  dsimp only
  omega

/--
id: F1308
from: [I0199]
keywords: [Qwen3, memory, product tree]

The eleven-tree mix and the largest restored tables have these element and byte counts.
-/
theorem dimensions :
    let n : ℕ := 1237319680
    2*n = 2474639360 ∧ n/8 = 154664960 ∧ n/16 = 77332480 ∧
    16*(2^28 / 8) = 536870912 ∧ 16*(2^28 / 4) = 1073741824 := by
  decide

end Akita.ShortRebuild
