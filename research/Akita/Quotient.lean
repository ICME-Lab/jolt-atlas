import Akita.ExactAttention
import Akita.ScoreBridge
import Akita.Routed

/-! The verifier does not need to form causal pairs for a contracted
remainder. What still needs to be proved is membership of *all* the
virtual remainders, with the same quotient as in the weighted lookup. -/
namespace Akita.Quotient
open Finset ExactAttention RoundTie

def rem (d u : ℤ) := d - 1048576*u

/--
id: F0645
from: [I0144]
keywords: [causal attention, score gap, 20-bit remainder]

A nonnegative quotient and a twenty-bit remainder give both the ordering and the exact bin.
-/
theorem divRem (d u : ℤ) :
    (0 ≤ u ∧ 0 ≤ rem d u ∧ rem d u < 1048576) ↔
      0 ≤ d ∧ u = d / 1048576 := by
  unfold rem
  omega

/--
id: F0646
from: [I0144, F0325, F0645]
keywords: [causal attention, score gap, modular wraparound]

A bounded directed score difference cannot be congruent to another admitted quotient and remainder.
-/
theorem liftGap (d u r : ℤ) (hd : |d| ≤ 2^54) (hu : 0 ≤ u ∧ u < 2^35)
    (hr : 0 ≤ r ∧ r < 2^20)
    (eq : (d : ZMod P) = ((1048576*u+r : ℤ) : ZMod P)) :
    0 ≤ d ∧ u = d / 1048576 ∧ r = d % 1048576 := by
  have h := Parity.no_wrap (M:=2^55) (ha:=hd.trans (by decide))
    (hb:=show |1048576*u+r| ≤ 2^55 from by rw [abs_le]; omega) (by decide) eq
  omega

/--
id: F0647
from: [I0144, F0477, F0645]
keywords: [causal attention, score gap, reference maximum]

An actual reference key and a valid decomposition for every causal pair force an attained maximum, all table addresses and a positive denominator.
-/
theorem maximum {J : Type*} (e : ℕ → ℤ) (s u : J → ℤ)
    (a : Finset J) (j : J) (hit : j ∈ a)
    (ok : ∀ i ∈ a, 0 ≤ u i ∧ 0 ≤ rem (s j-s i) (u i) ∧ rem (s j-s i) (u i) < 1048576)
    (pos : ∀ i < 4096, 0 ≤ e i) (top : e 0 = 127) :
    (∀ i ∈ a, s i ≤ s j) ∧
    (∀ i ∈ a, weight e (s j) (s i) = e (min 4095 (u i).toNat)) ∧
    127 ≤ ∑ i ∈ a, weight e (s j) (s i) := by
  refine ⟨fun i hi => ?_,fun i hi => ?_,denominator e pos top (s j) s a j hit rfl⟩
  · have h := (divRem _ _).mp (ok i hi)
    omega
  · have h := (divRem _ _).mp (ok i hi)
    unfold weight
    congr 2
    omega

def lo (n z v : ℤ) := 2*n+z-2*z*v
def hi (n z v : ℤ) := 2*z-1-lo n z v

/--
id: F0648
from: [I0144]
keywords: [causal attention, score gap, virtual remainder]

Two short virtual integers characterize the required quotient including negative half-integer ties.
-/
theorem rounding (n z v t : ℤ) (hz : 0 < z ∧ z ≤ 127*t) :
    (0 ≤ lo n z v ∧ lo n z v < 254*t ∧ 0 ≤ hi n z v ∧ hi n z v < 254*t) ↔
    v = (2*n+z) / (2*z) := by
  have h : 0 < 2*z := by omega
  have low := Int.le_ediv_iff_mul_le h (a:=v) (b:=2*n+z)
  have high := Int.ediv_lt_iff_lt_mul h (a:=2*n+z) (b:=v+1)
  unfold hi lo
  rw [add_mul,one_mul] at high
  rw [mul_comm v] at low high
  omega

/--
id: F0649
from: [I0144, F0481, F0648]
keywords: [causal attention, score gap, rounding bounds]

For at most 131072 positions the bounded rounding constraints lift from the prime field under the stated numerator and output bounds.
-/
theorem roundedLift (n z v t a b : ℤ)
    (ht : t ≤ 2^17) (hz : 0 < z ∧ z ≤ 127*t)
    (hn : |n| ≤ 2^47) (hv : |v| ≤ 2^23)
    (ha : 0 ≤ a ∧ a < 254*t) (hb : 0 ≤ b ∧ b < 254*t)
    (ea : (lo n z v : ZMod P) = (a : ZMod P)) (eb : (hi n z v : ZMod P) = (b : ZMod P)) :
    v = (2*n+z) / (2*z) := by
  have hzv : |2*z*v| ≤ (2:ℤ)^25 * 2^23 := by
    rw [abs_mul]
    exact mul_le_mul (by rw [abs_le]; omega) hv (abs_nonneg _) (by decide)
  rw [abs_le] at hn hzv
  have x : lo n z v = a := by
    refine Parity.no_wrap (M:=2^50) ?_ ?_ (by decide) ea
    · rw [abs_le]; unfold lo; omega
    · rw [abs_le]; omega
  have y : hi n z v = b := by
    refine Parity.no_wrap (M:=2^50) ?_ ?_ (by decide) eb
    · rw [abs_le]; unfold hi; omega
    · rw [abs_le]; omega
  apply (rounding n z v t hz).mp
  rw [x,y]
  exact ⟨ha.1,ha.2,hb⟩

/--
id: F0650
from: [I0144, F0648]
keywords: [causal attention, score gap, negative ties]

A negative half tie uses the lower endpoint. Testing only the upper slack can accept an incorrect output.
-/
theorem tie : lo (-1) 2 0 = 0 ∧ hi (-1) 2 (-1) < 0 ∧
    hi (-2) 2 10 < 254 ∧ 0 ≤ hi (-2) 2 10 ∧ lo (-2) 2 10 < 0 := by decide

section contraction
variable {T S C F : Type*} [Field F] [Fintype T] [Fintype S] [Fintype C]

/--
id: F0651
from: [I0144, F0328]
keywords: [causal attention, score gap, prefix sums]

A masked gap with product weights reduces to prefix sums of the weighted keys and a weighted sum of row maxima.
-/
theorem gap (mask : T → S → F) (a : T → F) (b : S → F)
    (q : T → C → F) (k : S → C → F) (m : T → F) :
    (∑ t, ∑ s, mask t s * a t * b s * (m t - ∑ c, q t c * k s c)) =
    ∑ t, a t * (m t * (∑ s, mask t s*b s) -
      ∑ c, q t c * (∑ s, mask t s*b s*k s c)) := by
  refine sum_congr rfl fun t _ => ?_
  simp only [mul_sub,mul_sum,sum_sub_distrib]
  congr 1
  · exact sum_congr rfl fun _ _ => by ring
  · rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0652
from: [I0144, F0648]
keywords: [causal attention, score gap, centered numerator]

A linear combination of denominator and centered numerator checks only needs one channel projection each of values and outputs.
-/
theorem values (w : T → S → F) (v : S → C → F) (y : T → C → F)
    (a u : T → F) (b : C → F) :
    (∑ t, ((u t * ∑ s, w t s) + ∑ c, a t * b c *
       ((∑ s, w t s*v s c) - y t c * ∑ s, w t s))) =
    ∑ t, ∑ s, w t s * (u t + a t*((∑ c, b c*v s c)-(∑ c, b c*y t c))) := by
  apply sum_congr rfl
  intro t _
  simp only [mul_add,mul_sub,mul_sum,sum_add_distrib,sum_sub_distrib]
  congr 1
  · exact sum_congr rfl fun _ _ => by ring
  · congr 1
    · rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    · rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0653
from: [I0144, F0633, F0652]
keywords: [causal attention, score gap, lookup histogram]

Collecting the projected weights by lookup index preserves the scalar claim.
-/
theorem histogram {U : Type*} [Fintype U] [DecidableEq U]
    (e : U → F) (key : T → U) (w : T → F) :
    (∑ t, e (key t) * w t) = ∑ v, e v * ∑ t, if key t = v then w t else 0 :=
  (Routed.group key e w).symm

end contraction

/--
id: F0654
from: [I0143, I0144]
keywords: [causal attention, score gap, communication cost]

Per-position transport and the two causal arithmetic counts for this fixed shape.
-/
theorem counts :
    169*2*1024 = 346112 ∧ 28*16*128/2 = 28672 ∧
    28672*1024*1025 = 30094131200 ∧
    28672*8192*8193 = 1924380229632 ∧
    28*16*1024*128 = 58720256 := by decide

end Akita.Quotient
