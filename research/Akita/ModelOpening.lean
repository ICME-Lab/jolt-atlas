import Akita.Inner

/-! Bounds for the two shared transforms in a W13 registration.
    The correctness of the modular convolution is an explicit hypothesis. -/
namespace Akita.ModelOpening
open Finset Inner
variable {I : Type*}
set_option exponentiation.threshold 256

def low (x : ℤ) := (x + 2^21) % 2^22 - 2^21
def carry (x : ℤ) := x / 2^22 + x / 2^21 % 2
def mid (x : ℤ) := carry x % 2^21
def top (x : ℤ) := carry x / 2^21

/--
id: F1577
from: [I0233, E01952]
keywords: [centered limb, carry, signed decomposition, 64-bit setup]

Extracting the carry before the addition avoids overflow at the top of UInt64.
The highest part may take the endpoint 2^21.
-/
theorem digits (x : ℤ) (h : 0 ≤ x) (e : x < 2^64) :
    carry x = (x + 2^21) / 2^22 ∧
    x = low x + 2^22 * mid x + 2^43 * top x ∧
    |low x| ≤ 2^21 ∧ |mid x| ≤ 2^21 ∧ |top x| ≤ 2^21 := by
  simp only [low, mid, top, carry, abs_le]
  omega

/--
id: F1578
from: [I0233, F0576]
keywords: [Chinese remainder theorem, W13, negacyclic convolution, signed product bound]

One negacyclic output uses at most 2^25 signed products, including wrap signs.
Two specified residues reconstruct the result even at a digit of magnitude 4096.
-/
theorem oneLimb (s : Finset I) (n : s.card ≤ 2^25) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 2^21) (hw : ∀ i ∈ s, |w i| ≤ 4096)
    (u v : ℤ) (hu : dot s a w % p = u) (hv : dot s a w % q = v) :
    liftPair u v = dot s a w ∧ |dot s a w| ≤ 2^58 := by
  have bound : |dot s a w| ≤ 2^58 := by
    unfold dot
    calc
      _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ s, (2:ℤ)^21*4096 := by
        refine sum_le_sum fun i hi => ?_
        rw [abs_mul]
        exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by norm_num)
      _ ≤ _ := by rw [sum_const, nsmul_eq_mul]; omega
  rw [←hu, ←hv]
  exact ⟨liftExact _ (bound.trans (by decide)), bound⟩

/--
id: F1579
from: [I0233, F1577, F1578]
keywords: [shared NTT, W13, inner commitment, signed reconstruction, 128-bit arithmetic]

The three pairs of residues suffice for one complete integer coefficient.
All three shifts and both additions fit in signed 128 bits.
-/
theorem combine (s : Finset I) (n : s.card ≤ 2^25) (a w : I → ℤ)
    (ha : ∀ i ∈ s, 0 ≤ a i ∧ a i < 2^64) (hw : ∀ i ∈ s, |w i| ≤ 4096)
    (u v : (ℤ → ℤ) → ℤ)
    (hu : ∀ f ∈ [low, mid, top], dot s (f ∘ a) w % p = u f)
    (hv : ∀ f ∈ [low, mid, top], dot s (f ∘ a) w % q = v f) :
    let z := fun f => liftPair (u f) (v f)
    z low + 2^22*z mid + 2^43*z top = dot s a w ∧
    |z low| ≤ 2^58 ∧ |2^22*z mid| ≤ 2^80 ∧ |2^43*z top| ≤ 2^101 ∧
    |z low + 2^22*z mid| < 2^81 ∧ |z low + 2^22*z mid + 2^43*z top| < 2^102 := by
  have h := fun i hi => (digits (a i) (ha i hi).1 (ha i hi).2).2
  have first : low ∈ [low,mid,top] := .head _
  have second : mid ∈ [low,mid,top] := .tail _ (.head _)
  have third : top ∈ [low,mid,top] := .tail _ (.tail _ (.head _))
  obtain ⟨el,bl⟩ := oneLimb s n (low ∘ a) w (fun i hi => (h i hi).2.1)
    hw _ _ (hu _ first) (hv _ first)
  obtain ⟨em,bm⟩ := oneLimb s n (mid ∘ a) w (fun i hi => (h i hi).2.2.1)
    hw _ _ (hu _ second) (hv _ second)
  obtain ⟨et,bt⟩ := oneLimb s n (top ∘ a) w (fun i hi => (h i hi).2.2.2)
    hw _ _ (hu _ third) (hv _ third)
  dsimp only
  rw [el,em,et]
  constructor
  · unfold dot
    rw [mul_sum,mul_sum,←sum_add_distrib,←sum_add_distrib]
    refine sum_congr rfl fun i hi => ?_
    simp only [Function.comp_apply, ←mul_assoc, ←add_mul, ←(h i hi).1]
  · simp only [abs_le, abs_lt] at bl bm bt ⊢
    omega

/--
id: F1580
from: [I0233, E01953]
keywords: [Shoup multiplication, lazy reduction, high multiplication, number theoretic transform]

A precomputed floor quotient and the high 32 bits of the product give a
remainder in [0,2r). The low half of the subtraction recovers it exactly.
-/
theorem shoup (r x y : ℤ) (hr : 0 < r) (small : 4*r < 2^32)
    (hx : 0 ≤ x) (size : x < 2^32) (hy : 0 ≤ y) (lt : y < r) :
    let k := (y * 2^32) / r
    let t := x * k / 2^32
    let v := x*y - t*r
    0 ≤ k ∧ k < 2^32 ∧ 0 ≤ v ∧ v < 2*r ∧
    (x*y % 2^32 - t*r % 2^32) % 2^32 = v ∧ v % r = x*y % r := by
  let k := (y * 2^32) / r
  let t := x * k / 2^32
  have lo : k*r ≤ y * 2^32 := Int.ediv_mul_le _ hr.ne'
  have hi : y * 2^32 < (k+1)*r := Int.lt_ediv_add_one_mul_self _ hr
  have lt₁ : t * 2^32 ≤ x*k := by unfold t; omega
  have lt₂ : x*k < (t+1) * 2^32 := by unfold t; omega
  have hp := mul_le_mul_of_nonneg_left lo hx
  have hq := mul_le_mul_of_nonneg_left hi.le hx
  have f := mul_le_mul_of_nonneg_right lt₁ hr.le
  have g := mul_lt_mul_of_pos_right lt₂ hr
  have j := mul_lt_mul_of_pos_right size hr
  have v₀ : 0 ≤ x*y - t*r := by linarith only [hp,f]
  have v₁ : x*y - t*r < 2*r := by linarith only [hq,g,j]
  have kl : 0 ≤ k := Int.ediv_nonneg (by positivity) hr.le
  have ku : k < 2^32 := by
    by_contra! c
    have := mul_le_mul_of_nonneg_right c hr.le
    linarith only [this,lo,lt]
  refine ⟨kl,ku,v₀,v₁,?_,?_⟩
  · rw [←Int.sub_emod, Int.emod_eq_of_lt v₀ (by omega)]
  · rw [Int.sub_mul_emod_self_right]

/--
id: F1581
from: [I0233, E01953]
keywords: [butterfly, lazy reduction, 32-bit arithmetic, negacyclic transform]

Both outputs of the lazy radix-two butterfly remain valid words. A
conditional subtraction on the left input keeps the sum below four moduli.
-/
theorem butterfly (r x v : ℤ) (hr : 0 < r) (small : 4*r < 2^32)
    (hx : 0 ≤ x) (a : x < 4*r) (hv : 0 ≤ v) (b : v < 2*r) :
    let u := if x ≥ 2*r then x-2*r else x
    0 ≤ u ∧ u < 2*r ∧ u+v < 4*r ∧ 0 ≤ u+2*r-v ∧ u+2*r-v < 4*r ∧ u+2*r < 2^32 := by
  dsimp
  split <;> omega

/--
id: F1582
from: [I0233, E01952]
keywords: [centered limb, W13, endpoint, residue reconstruction, overflow]

The unsigned 22-bit estimate covers magnitude 4095 but misses 4096.
Both moduli meet the fourfold upper bound.
-/
theorem margin :
    2^25 * (2^22-1) * (4095:ℤ) ≤ m/2 ∧ m/2 < 2^25 * (2^22-1)*4096 ∧
    2^58 < m/2 ∧ 4*p < 2^32 ∧ 4*q < 2^32 := by decide

end Akita.ModelOpening
