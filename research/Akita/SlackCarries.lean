import Akita.Carrier
import Akita.SlackWeights
import Akita.ChannelSlots
import Akita.Quotient

/-! I0183. The two rounding slacks use a common occupancy flag.
Only occupied blocks contribute the signed-to-unsigned shift. -/
namespace Akita.SlackCarries
open Finset Quotient RoundTie

def join (low : ℤ) (used : Bool) (signed : ℤ) :=
  low + 65536 * (if used then signed + 127 else 0)

/--
id: F1090
from: [I0183]
keywords: [range table, slack carry, signed digit]

A slack below 254 times the height at up to 65,536 rows has an exact low word and a signed high digit shifted by 127.
-/
theorem split (t x : ℤ) (ht : t ≤ 65536) (hx : 0 ≤ x ∧ x < 254*t) :
    0 ≤ x % 65536 ∧ x % 65536 < 65536 ∧ |x / 65536 - 127| ≤ 127 ∧
    join (x % 65536) true (x / 65536 - 127) = x := by
  simp only [join, ↓reduceIte, abs_le]
  omega

/--
id: F1091
from: [I0183]
keywords: [16-bit range, short context, slack carry]

Through height 258 every allowed slack is complete without any high word.
-/
theorem short (t x : ℤ) (ht : t ≤ 258) (hx : 0 ≤ x ∧ x < 254*t) :
    join (x % 65536) false 0 = x := by
  simp only [join, Bool.false_eq_true, ↓reduceIte]
  omega

/--
id: F1092
from: [I0183]
keywords: [signed digit, zero block, integer bound]

An admitted word and either high mode determine a nonnegative integer below 255 times the low radix.
-/
theorem range (l d : ℤ) (b : Bool) (hl : 0 ≤ l ∧ l < 65536) (hd : |d| ≤ 127) :
    0 ≤ join l b d ∧ join l b d < 255*65536 := by
  rw [abs_le] at hd
  cases b <;> simp only [join, Bool.false_eq_true, ↓reduceIte] <;> omega

def fieldJoin {F : Type*} [Field F] (low x : F) (b : Bool) :=
  low + 65536 * (if b then x + 127 else 0)

/--
id: F1093
from: [I0183, F0904, F1092]
keywords: [field lift, signed slot, omitted high word]

An occupied cell needs the shifted table test. An omitted cell has carry zero even for an arbitrary unused field value.
-/
theorem liftWord {F : Type*} [Field F] (l : ℤ) (x : F) (b : Bool)
    (hl : 0 ≤ l ∧ l < 65536)
    (look : b = true → ∃ u : ℕ, u < 255 ∧ x + 127 = (u:F)) :
    ∃ a : ℤ, (0 ≤ a ∧ a < 255*65536) ∧ fieldJoin (l:F) x b = (a:F) := by
  cases b
  · refine ⟨join l false 0, range l 0 false hl (by decide), ?_⟩
    simp [fieldJoin, join]
  · obtain ⟨u,hu,e⟩ := look rfl
    obtain ⟨d,hd,ex⟩ := ChannelSlots.integer x u hu e
    refine ⟨join l true d, range l d true hl hd, ?_⟩
    simp [fieldJoin, join, ex]

local instance pPrime : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F1094
from: [I0183, F0049, F0649, F1093]
keywords: [fp64, exact rounding, modular wraparound]

The low tests and the occupied high lookups force the intended signed quotient under the displayed bounds. The relaxed bound in the field lift admits even a nonminimal high representation.
-/
theorem exactOutput (n z v t l r : ℤ) (x y : ZMod P) (used : Bool)
    (ht : t ≤ 65536) (hz : 0 < z ∧ z ≤ 127*t)
    (hn : |n| ≤ 2^47) (hv : |v| ≤ 2^23)
    (hl : 0 ≤ l ∧ l < 65536) (hr : 0 ≤ r ∧ r < 65536)
    (lx : used = true → ∃ u : ℕ, u < 255 ∧ x + 127 = (u:ZMod P))
    (ly : used = true → ∃ u : ℕ, u < 255 ∧ y + 127 = (u:ZMod P))
    (ea : (lo n z v : ZMod P) = fieldJoin (l:ZMod P) x used)
    (eb : (hi n z v : ZMod P) = fieldJoin (r:ZMod P) y used) :
    v = (2*n+z) / (2*z) := by
  obtain ⟨a,ha,e⟩ := liftWord l x used hl lx
  obtain ⟨b,hb,f⟩ := liftWord r y used hr ly
  exact roundedLift n z v (2^17) a b le_rfl (by omega) hn hv
    (by omega) (by omega) (ea.trans e) (eb.trans f)

/--
id: F1095
from: [I0183, F0648, F1090]
keywords: [rounding, completeness, slack decomposition]

Whenever the quotient is correct both slacks can be represented with the common occupancy flag set, subject to physical slot availability.
-/
theorem complete (n z v t : ℤ) (ht : t ≤ 65536) (hz : 0 < z ∧ z ≤ 127*t)
    (eq : v = (2*n+z) / (2*z)) :
    ∀ a ∈ ({lo n z v, hi n z v} : Finset ℤ),
      ∃ l d : ℤ, (0 ≤ l ∧ l < 65536) ∧ |d| ≤ 127 ∧ join l true d = a := by
  have hb := (rounding n z v t hz).mpr eq
  intro a ha
  simp only [mem_insert,mem_singleton] at ha
  obtain ⟨l,h,d,e⟩ := split t a ht (by omega)
  exact ⟨_,_,⟨l,h⟩,d,e⟩

/--
id: F1096
from: [I0183, F0648]
keywords: [constant attention, 16-bit overflow, counterexample]

With zero numerator and denominator 127 times the prefix length both slacks first exceed one word at length 517.
-/
theorem boundary (t : ℤ) (ht : 0 < t) :
    (lo 0 (127*t) 0 < 65536 ↔ t ≤ 516) ∧
    (hi 0 (127*t) 0 < 65536 ↔ t ≤ 516) ∧
    (0:ℤ) = (2*0+127*t) / (2*(127*t)) := by
  refine ⟨by unfold lo; omega, by unfold hi lo; omega, ?_⟩
  exact (rounding 0 (127*t) 0 t (by omega)).mp (by unfold hi lo; omega)

/--
id: F1097
from: [I0183, F0648]
keywords: [trace buffer, complement, denominator]

For a correct output one full slack and the denominator suffice to recover the other.
-/
theorem recover (n z v : ℤ) (hz : 0 < z) (eq : v = (2*n+z) / (2*z)) :
    0 ≤ lo n z v ∧ lo n z v < 2*z ∧ 2*z - 1 - lo n z v = hi n z v := by
  have h := (rounding n z v z (by omega)).mpr eq
  unfold hi at *
  omega

def word (z j : ℕ) := 2^31 + z*1024 + j

/--
id: F1098
from: [I0183]
keywords: [Metal, winning key, denominator, bit packing]

The marked winner fits an unsigned word with the complete denominator at height 1,024 and both fields recover exactly.
-/
theorem unpack (z j : ℕ) (hz : z ≤ 127*1024) (hj : j < 1024) :
    2^31 ≤ word z j ∧ word z j < 2^32 ∧
    (word z j - 2^31) / 1024 = z ∧ word z j % 1024 = j := by
  unfold word
  omega

/--
id: F1099
from: [I0183]
keywords: [tile, row decomposition, channel]

Each time and channel address splits into one of 128 blocks and a position inside a 1,024-word slot without gaps.
-/
theorem address (i c : ℕ) (hi : i < 1024) (hc : c < 128) :
    i / 8 < 128 ∧ i % 8 * 128 + c < 1024 ∧
    i / 8 * 1024 + (i % 8 * 128 + c) = i * 128 + c := by omega

/--
id: F1100
from: [I0183]
keywords: [slot capacity, reciprocal, difference]

The number of additional pairs is limited by both the physical table with reserved scales and the range domain with difference rows.
-/
theorem capacity (a d k : ℕ) (ha : a+171 ≤ 20480) (hd : a+d ≤ 32768) :
    (a+2*k+171 ≤ 20480 ∧ a+2*k+d ≤ 32768) ↔
      k ≤ min ((20480-a-171)/2) ((32768-a-d)/2) := by
  omega

/--
id: F1101
from: [I0183, F0907]
keywords: [affine shift, sparse reads, equality weights]

A normalized slot read adds exactly one shift per selected block. Absent blocks contribute no shift.
-/
theorem unsignedProjection {I J T R : Type*} [CommRing R]
    (s : Finset I) (t : Finset T) (used : I → Bool)
    (slot : I → J) (h : J → T → R) (c : I → R) (w : T → R)
    (unit : ∑ j ∈ t, w j = 1) :
    (∑ i ∈ s, ∑ j ∈ t, (if used i then h (slot i) j + 127 else 0)*c i*w j) =
      ∑ i ∈ s with used i, c i * ((∑ j ∈ t, h (slot i) j * w j) + 127) := by
  rw [ChannelSlots.project s t used slot (fun k j => h k j + 127) c w]
  simp only [add_mul, sum_add_distrib, ← mul_sum, unit, mul_one]

/--
id: F1102
from: [I0183, F1040]
keywords: [weighted lookup, virtual slack, carry]

Subtracting the two high limbs leaves the original coefficients of the denominator and the difference between numerator and scaled output intact.
-/
theorem lowProjection {R : Type*} [CommRing R] (a b n z v x y : R) :
    a * (2*n + z - 2*z*v - 65536*x) + b * (2*z-1-(2*n + z - 2*z*v)-65536*y) =
      z*(a+b) + 2*(a-b)*(n-z*v) - b - 65536*(a*x+b*y) := by ring

end Akita.SlackCarries
