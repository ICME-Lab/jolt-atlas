import Akita.SquaredRadius

/-! I0608. A single signed carry suffices even when a Q10 RMS
direction is wider than its signed word. The directory is public. -/
namespace Akita.SparseDirection
open Finset SquaredRadius
open RadiusCrossing (rn nearest)
variable {n : ℕ}
def carry (z : ℤ) := (z+32768)/65536
def low (z : ℤ) := z-65536*carry z
def support (h : Vec n) := univ.filter fun i => carry (h i) ≠ 0
def toll (z : ℤ) := z^2-|z|

/--
id: F4092
from: [I0608]
keywords: [signed carry, exception support, integer cost]

The least cost of leaving the centered interval is paid at +32768.
At other coordinates the cost remains nonnegative.
-/
theorem pay (z : ℤ) :
    0 ≤ toll z ∧ (carry z ≠ 0 → 32768*32767 ≤ toll z) := by
  have nz : 0 ≤ |z| * (|z|-1) := by
    by_cases h : z = 0
    · simp [h]
    · have := abs_pos.mpr h
      exact mul_nonneg (abs_nonneg _) (by omega)
  have e : toll z = |z| * (|z|-1) := by unfold toll; linarith only [sq_abs z]
  rw [e]
  refine ⟨nz,fun h => ?_⟩
  unfold carry at h
  have := le_abs_self z
  have := neg_le_abs z
  exact mul_le_mul (by omega) (by omega) (by decide) (abs_nonneg _)

/--
id: F4093
from: [I0608, F4092]
keywords: [sparse direction, support size, signed storage, norm budget]

Every escaping coordinate spends from the same strict budget.
-/
theorem count (h : Vec n) {A : ℤ} (ok : energy h-l1 h < A) :
    ((support h).card:ℤ) * (32768*32767) < A := by
  have sum : (∑ i, toll (h i)) = energy h - l1 h := by
    simp only [toll,energy,l1,sum_sub_distrib]
  calc
    _ = ∑ _i ∈ support h, (32768:ℤ)*32767 := by rw [sum_const,nsmul_eq_mul]
    _ ≤ ∑ i ∈ support h, toll (h i) :=
      sum_le_sum fun i hi => (pay (h i)).2 (mem_filter.mp hi).2
    _ ≤ ∑ i, toll (h i) :=
      sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => (pay (h i)).1
    _ < A := sum ▸ ok

/--
id: F4094
from: [I0608, F4092]
keywords: [centered radix, one carry, direction entry, universal cap]

At every squared radius through the 4B Q10 one, the signed
correction is in {−1,0,1} and the full integer has magnitude below 65536.
-/
theorem digits (h : Vec n) {A : ℤ} (cap : A ≤ 2560*1024^2)
    (ok : energy h-l1 h < A) (i : Fin n) :
    |h i| < 65536 ∧ |carry (h i)| ≤ 1 ∧ -32768 ≤ low (h i) ∧ low (h i) < 32768 := by
  have sm : toll (h i) ≤ ∑ j, toll (h j) :=
    single_le_sum (f:=fun j => toll (h j)) (fun j _ => (pay (h j)).1) (mem_univ i)
  have eq : (∑ j, toll (h j)) = energy h-l1 h := by
    simp only [toll,energy,l1,sum_sub_distrib]
  have l : |h i| < 65536 := by
    by_contra! bad
    have bound : (65536:ℤ)*65535 ≤ |h i| * (|h i|-1) :=
      mul_le_mul bad (by omega) (by decide) (abs_nonneg _)
    have lower : (65536:ℤ)*65535 ≤ toll (h i) := by
      unfold toll
      linarith only [sq_abs (h i),bound]
    omega
  refine ⟨l,?_⟩
  rw [abs_lt] at l
  unfold low carry
  rw [abs_le]
  omega

/--
id: F4095
from: [I0608, F4090, F4093]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, Qwen4, sparse high digits]

Bound the address count after a passing score. The final clause
also covers Q8 hidden and Q11 recurrent directions.
-/
theorem ceilings (x h : Vec n) (E A d : ℤ) (he : 0 < E) (hd : 0 < d)
    (near : SquaredRadius.round x d = h) (ok : score x h E A d ≤ 0) :
    (A ≤ 2560*1024^2 → (support h).card ≤ 2) ∧
    (A ≤ 1024*1024^2 → (support h).card ≤ 1) ∧
    (A ≤ 32768*32767 → (support h).card = 0) := by
  have b := count h (budget x h E A d he hd near ok)
  omega

/--
id: F4096
from: [I0608, F3039]
keywords: [predecessor witness, signed carry, ladder spacing, change vector]

Even the full carried direction needs a jump of at most four at
the immediately preceding positive divisor.
-/
theorem jump (x a d : ℤ) (ha : 0 < a) (ad : a < d)
    (gap : 16384*(d-a) < a) (small : |rn x d| < 65536) :
    |rn x a-rn x d| ≤ 4 := by
  have ra := (nearest x a _ ha).mp rfl
  have rd := (nearest x d _ (ha.trans ad)).mp rfl
  have size : |(d-a)*rn x d| ≤ (d-a)*65535 := by
    rw [abs_mul,abs_of_pos (sub_pos.mpr ad)]
    exact mul_le_mul_of_nonneg_left (by omega) (sub_nonneg.mpr ad.le)
  have close : |2*a*(rn x a-rn x d)| < 2*a*5 := by
    rw [abs_lt]
    rw [abs_le] at size
    constructor <;> linarith only [ra.1,ra.2,rd.1,rd.2,size.1,size.2,gap,ha,ad]
  rw [abs_mul,abs_of_pos (show 0 < 2*a by omega)] at close
  have := lt_of_mul_lt_mul_left close (by omega)
  omega

/--
id: F4097
from: [I0608]
keywords: [sparse correction, dot product, trace opening, public direction]

Every linear read can use the signed plane and the same sparse
public correction. This includes a later projection whose weights
are only known after the direction has been fixed.
-/
theorem read (h w : Vec n) :
    dot w h = (∑ i, w i*low (h i)) + 65536*∑ i ∈ support h, w i*carry (h i) := by
  have eq : (∑ i ∈ support h, w i*carry (h i)) = ∑ i, w i*carry (h i) := by
    refine sum_subset (subset_univ _) fun i _ hi => ?_
    have z : carry (h i) = 0 := by simpa [support] using hi
    rw [z,mul_zero]
  rw [eq,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by unfold low;ring

/--
id: F4098
from: [I0608]
keywords: [signed norm, public carry, sparse square correction]

The norm update includes the low-carry cross term.
-/
theorem corrected (h : Vec n) :
    energy h = (∑ i, low (h i)^2) +
      65536*(∑ i ∈ support h, carry (h i)*(2*low (h i)+65536*carry (h i))) := by
  let f := fun i => carry (h i)*(2*low (h i)+65536*carry (h i))
  have eq : (∑ i ∈ support h, f i) = ∑ i, f i := by
    refine sum_subset (subset_univ _) fun i _ hi => ?_
    have z : carry (h i) = 0 := by simpa [support] using hi
    unfold f
    rw [z,zero_mul]
  change energy h = _ + 65536*∑ i ∈ support h, f i
  rw [eq,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun i _ => by unfold f low;ring

end Akita.SparseDirection
