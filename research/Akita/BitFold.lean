import Akita.BitCells
import Akita.PairAcc

/-! Bit sources with shared public translation at each destination. -/

namespace Akita.BitFold
open Finset

def word (a b c d : ℤ) := a + 256*b + 65536*c + 16777216*d
def clean (w n : ℤ) := (w % 4294967296 + n * 16843009) % 4294967296

/--
id: F0138
from: [I0074, F0125]
keywords: [Boolean Fold, packed accumulation, negacyclic shift]

Every shift of U = X⁸ preserves all eight subring lanes and their wrap.
-/
theorem rotate (i s : Fin 128) (j : Fin 8) :
    (8*i.val + j.val + 8*s.val) % 1024 = 8*((i.val+s.val)%128) + j.val ∧
    ((1024 ≤ 8*i.val + j.val + 8*s.val) ↔ (128 ≤ i.val+s.val)) := by omega

/--
id: F0139
from: [I0074, F0126]
keywords: [Boolean Fold, packed accumulation, word correction]

Correct a wrapped word once for all four lanes, even if individual
uncorrected sums do not fit a signed byte.
-/
theorem translate (a b c d n : ℤ)
    (ha : 0 ≤ a+n ∧ a+n ≤ 255) (hb : 0 ≤ b+n ∧ b+n ≤ 255)
    (hc : 0 ≤ c+n ∧ c+n ≤ 255) (hd : 0 ≤ d+n ∧ d+n ≤ 255) :
    let w := clean (word a b c d) n
    w%256 - n = a ∧ w/256%256 - n = b ∧ w/65536%256 - n = c ∧ w/16777216 - n = d := by
  unfold clean word
  rw [Int.emod_add_emod]
  omega

variable {I : Type*}

def negs (s : Finset I) (neg : I → Bool) : ℤ := ∑ i ∈ s, if neg i then 1 else 0
def side (neg : Bool) (x : ℤ) := if neg then -x else x
def bit (b : Bool) : ℤ := if b then 1 else 0
def response (s : Finset I) (neg : I → Bool) (b : I → Bool) :=
  ∑ i ∈ s, side (neg i) (bit (b i))

/--
id: F0140
from: [I0074, F0131]
keywords: [Boolean Fold, packed accumulation, translated interval]

On the reachable support, adding the number of negative terms changes
the signed sum into an ordinary count. The count works for any binary data.
-/
theorem interval (s : Finset I) (neg b : I → Bool) :
    0 ≤ response s neg b + negs s neg ∧ response s neg b + negs s neg ≤ s.card := by
  unfold response negs
  rw [← sum_add_distrib]
  constructor
  · apply sum_nonneg
    intro i _
    cases neg i <;> cases b i <;> norm_num [side,bit]
  · refine (sum_le_sum (g := fun _ => (1:ℤ)) ?_).trans (by simp)
    intro i _
    cases neg i <;> cases b i <;> norm_num [side,bit]

/--
id: F0141
from: [I0074, F0138, F0139, F0140]
keywords: [Boolean Fold, packed accumulation, 31 taps]

Eight blocks of 31 taps fit in one modular word. The correction
depends on the signs, never on the secret bits or their distribution.
-/
theorem recover (s : Finset I) (cap : s.card ≤ 255) (neg a b c d : I → Bool) :
    let n := negs s neg
    let w := clean (∑ i ∈ s, side (neg i)
      (word (bit (a i)) (bit (b i)) (bit (c i)) (bit (d i)))) n
    w%256 - n = response s neg a ∧ w/256%256 - n = response s neg b ∧
    w/65536%256 - n = response s neg c ∧ w/16777216 - n = response s neg d := by
  have hw : (∑ i ∈ s, side (neg i)
      (word (bit (a i)) (bit (b i)) (bit (c i)) (bit (d i)))) =
      word (response s neg a) (response s neg b) (response s neg c) (response s neg d) := by
    unfold word response
    simp only [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    cases neg i <;> simp only [side, Bool.false_eq_true, ↓reduceIte]
    ring
  have bounds (v : I → Bool) : 0 ≤ response s neg v + negs s neg ∧
      response s neg v + negs s neg ≤ 255 := by
    have h := interval s neg v
    omega
  rw [hw]
  exact translate _ _ _ _ _ (bounds a) (bounds b) (bounds c) (bounds d)

/--
id: F0142
from: [I0074, F0141]
keywords: [Boolean Fold, packed accumulation, carry collision]

With 256 positive contributions the first coordinate can carry
into the second. A shared translation cannot restore injectivity.
-/
theorem collision (n : ℤ) : clean (word 256 0 0 0) n = clean (word 0 1 0 0) n := by rfl

/--
id: F0143
from: [I0074, F0047, F0130]
keywords: [Boolean Fold, packed accumulation, octal overflow]

Four balanced octal digits suffice with a stronger honest-sign
guarantee than for the pair code and four times as many outputs.
This uses a loose energy bound, independent of any input statistics.
-/
theorem overflow {J : Type*} [Fintype I] [DecidableEq I] [Fintype J]
    (w : J → I → ℝ) (count : Fintype.card J ≤ 2^26)
    (energy : ∀ j, ∑ i, w j i ^ 2 ≤ 256*31) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ∃ j, 1756 ≤ |Fold.signed (w j) s|) :
    (bad.card : ℝ) * 2^100 ≤ Fintype.card (I → Bool) := by
  have h := Fold.joint_tail w (by norm_num) (by norm_num) energy bad large
  have cap : (Fintype.card J : ℝ) ≤ 2^26 := by exact_mod_cast count
  have num : (2:ℝ)^127 ≤ Real.exp (1756^2 / (2 * (256*31))) := by
    calc
      _ ≤ Real.exp 1 ^ 127 := by
        have h1 : (2:ℝ) ≤ Real.exp 1 := by linarith [Real.exp_one_gt_d9]
        gcongr
      _ ≤ _ := by rw [← Real.exp_nat_mul]; gcongr; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2^100)).trans ?_
  rw [neg_div, Real.exp_neg]
  calc
    _ ≤ 2^26 * (2 * (Fintype.card (I → Bool) : ℝ) * ((2:ℝ)^127)⁻¹) * 2^100 := by gcongr
    _ = _ := by ring

end Akita.BitFold
