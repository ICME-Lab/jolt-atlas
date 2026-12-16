import Akita.SmallNorm
import Akita.ReverseScale

/-! I0519. Recover all signed-digit slopes using one integer square root. -/
namespace Akita.SharedSlopes
open SmallNorm

/--
id: F3485
from: [I0519, F3224, E03654]
keywords: [integer square root, power of two, shared scale, truncation]

Dropping low bits after an integer root is exact when the input
numerator factors accordingly. The divisor need not be a power of two.
-/
theorem drop (p d m : ℕ) (hd : 0 < d) (hm : 0 < m) :
    Nat.sqrt ((p*m)^2/d)/m = Nat.sqrt (p^2/d) := by
  have h (a : ℕ) : a ≤ Nat.sqrt ((p*m)^2/d)/m ↔ a ≤ Nat.sqrt (p^2/d) := by
    rw [Nat.le_div_iff_mul_le hm, Nat.le_sqrt', Nat.le_div_iff_mul_le hd,
      Nat.le_sqrt', Nat.le_div_iff_mul_le hd, mul_pow, mul_pow,
      mul_right_comm (a^2) (m^2) d]
    exact mul_le_mul_iff_left₀ (by positivity : 0 < m^2)
  exact le_antisymm ((h _).mp le_rfl) ((h _).mpr le_rfl)

/--
id: F3486
from: [I0519, F3224, F3485, E03654]
keywords: [nearest reciprocal root, nonadjacent form, Q10, gain slope]

A single 82-bit numerator gives every short-branch slope, including
the final half bit and the largest nonadjacent digit.
-/
theorem slopes (d b : ℕ) (hd : 0 < d) (hb : b ≤ 18) :
    nearest (2^(22+b)) d = (Nat.sqrt (2^82/d)/2^(18-b)+1)/2 := by
  have h := drop (2*2^(22+b)) d (2^(18-b)) hd (by positivity)
  rw [mul_assoc, ← pow_add, show 22+b+(18-b)=40 by omega] at h
  rw [show (2*2^40:ℕ)^2 = 2^82 by decide] at h
  unfold nearest
  rw [h]

/--
id: F3487
from: [I0519, F3485, E03655]
keywords: [integer square root, high word, coarse bracket, exact restoration]

The coarse root bounds all ten trials restoring the low bits.
-/
theorem bracket (d : ℕ) (hd : 0 < d) :
    Nat.sqrt (2^82/d) / 1024 = Nat.sqrt (2^62/d) := by
  have h := drop (2^31) d 1024 hd (by decide)
  rwa [show (2^31*1024:ℕ)^2 = 2^82 by decide,show (2^31:ℕ)^2=2^62 by decide] at h

/--
id: F3488
from: [I0519, F3487, E03654, E03655]
keywords: [word arithmetic, split multiplication, shift, square comparison]

The shifted two-part computation decides the full comparison, including
the case where the high part is exactly the boundary.
-/
theorem compareParts (k v : ℕ) :
    let w := k*(v%2^26)
    let u := k*(v/2^26)+w/2^26
    k*v ≤ 2^82 ↔ u<2^56 ∨ (u=2^56 ∧ w%2^26=0) := by
  dsimp only
  have h : k*v = k*(v%2^26)+2^26*(k*(v/2^26)) := by
    calc
      _ = k*(v%2^26+2^26*(v/2^26)) := by rw [Nat.mod_add_div]
      _ = _ := by ring
  omega

/--
id: F3489
from: [I0519, F3487, F3488, E03654, E03655]
keywords: [integer safety, 64-bit, signed-digit slope, power of two]

Every nonnegative operand of the split comparison fits an unsigned
machine word for the indicated trials, without taking an 82-bit product.
-/
theorem bounded (k d : ℕ) (hl : 4295 ≤ d) (hu : d < 2^43)
    (hk : k < 1024*(Nat.sqrt (2^62/d)+1)) :
    let v := k*d
    k < 2^35 ∧ v < 2^64 ∧ k*(v%2^26) < 2^61 ∧
      k*(v/2^26)+k*(v%2^26)/2^26 < 2^64 := by
  let a := Nat.sqrt (2^62/d)
  have ha : a^2*d ≤ 2^62 :=
    (Nat.le_div_iff_mul_le (by omega : 0<d)).mp (Nat.sqrt_le' _)
  have small : a < 2^25 := by
    by_contra! h
    have x := Nat.mul_le_mul (Nat.pow_le_pow_left h 2) hl
    change (2^25:ℕ)^2 * 4295 ≤ a^2*d at x
    omega
  have pos : 1 ≤ a := by
    rw [show a=Nat.sqrt (2^62/d) by rfl,Nat.le_sqrt',Nat.le_div_iff_mul_le (by omega : 0<d)]
    omega
  change k < 1024*(a+1) at hk
  have h1 : k < 2^35 := by omega
  have h2 : k^2*d ≤ 2^84 := by
    calc
      _ ≤ (2048*a)^2*d := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega) _)
      _ = 2048^2*(a^2*d) := by ring
      _ ≤ 2048^2*2^62 := Nat.mul_le_mul_left _ ha
      _ = _ := by decide
  let v := k*d
  have h3 : v < 2^64 := by
    have w : v^2 < 2^128 := by
      calc
        _ = k^2*d*d := by unfold v; ring
        _ ≤ 2^84*2^43 := Nat.mul_le_mul h2 hu.le
        _ < _ := by decide
    by_contra! h
    have := Nat.pow_le_pow_left h 2
    omega
  have h4 : k*(v%2^26)<2^61 :=
    (Nat.mul_lt_mul_of_lt_of_lt h1 (Nat.mod_lt _ (by decide : 0<2^26))).trans_le (by decide)
  have h5 : 2^26*(k*(v/2^26)) ≤ 2^84 := by
    calc
      _ = k*(2^26*(v/2^26)) := by ring
      _ ≤ k*v := Nat.mul_le_mul_left _ (Nat.mul_div_le _ _)
      _ = k^2*d := by unfold v; ring
      _ ≤ _ := h2
  exact ⟨h1,h3,h4,show k*(v/2^26)+k*(v%2^26)/2^26<2^64 by omega⟩

end Akita.SharedSlopes
