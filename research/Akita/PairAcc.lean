import Akita.PairGrid
import Akita.Signs
import Akita.Selector

/-! Neighbouring short coordinates receive a common negacyclic sign.
Only the integer execution is packed. Both field coordinates remain bound. -/

namespace Akita.PairAcc
open Finset

def pack (x y : ℤ) := x + 32768*y
def upper (w : ℤ) := (w + 16384) / 32768
def lower (w : ℤ) := w - 32768 * upper w

/--
id: F0125
from: [I0072, F0077]
keywords: [packed pair, signed accumulation, negacyclic shift]

Every U = X^8 shift respects each adjacent pair and its wrap sign.
-/
theorem rotate (i : Fin 512) (s : Fin 128) :
    (2*i.val + 8*s.val) % 1024 = 2*((i.val + 4*s.val)%512) ∧
    (2*i.val + 1 + 8*s.val) % 1024 = 2*((i.val + 4*s.val)%512)+1 ∧
    ((1024 ≤ 2*i.val + 8*s.val) ↔ (1024 ≤ 2*i.val + 1 + 8*s.val)) := by omega

/--
id: F0126
from: [I0072, F0120]
keywords: [packed pair, signed accumulation, exact decoding]

Exact decoding for every partial or full sum under the stated envelope.
-/
theorem decode (x y : ℤ) (hx : |x| ≤ 15872) (hy : |y| ≤ 15872) :
    |pack x y| ≤ 520109568 ∧ lower (pack x y) = x ∧ upper (pack x y) = y := by
  unfold lower upper pack
  rw [abs_le] at hx hy
  rw [abs_le]
  omega

/--
id: F0127
from: [I0072, F0120, F0126]
keywords: [packed pair, signed accumulation, 32-bit addition]

One signed 32-bit addition per contribution suffices for both
coordinates, in any order. Neither accumulator is reduced modulo the field.
-/
theorem partial_sum {I : Type*} (S : Finset I) (cap : S.card ≤ 256*31)
    (x y : I → ℤ) (hx : ∀ i ∈ S, |x i| ≤ 2) (hy : ∀ i ∈ S, |y i| ≤ 2) :
    let w := ∑ i ∈ S, pack (x i) (y i)
    |w| ≤ 520109568 ∧ lower w = ∑ i ∈ S, x i ∧ upper w = ∑ i ∈ S, y i := by
  have bound (z : I → ℤ) (small : ∀ i ∈ S, |z i| ≤ 2) : |∑ i ∈ S, z i| ≤ 15872 := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum small).trans ?_)
    rw [sum_const, nsmul_eq_mul]
    omega
  have e := decode _ _ (bound x hx) (bound y hy)
  simpa only [pack, sum_add_distrib, ← mul_sum] using e

/--
id: F0128
from: [I0072, F0119, F0125]
keywords: [packed pair, signed accumulation, affine read]

The same signs fold the centered numeric key. This read does not
determine the two separately required response coordinates.
-/
theorem affine {I : Type*} (S : Finset I) (c : I → ℤ) (i : I → PairGrid.Index) :
    (∑ j ∈ S, c j * (((PairGrid.key (i j)).val:ℤ)-8)) =
      2 * (∑ j ∈ S, c j * (PairGrid.point (i j)).1) +
      3 * (∑ j ∈ S, c j * (PairGrid.point (i j)).2) := by
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rw [PairGrid.code.2]
  ring

/--
id: F0129
from: [I0072, F0080]
keywords: [packed pair, signed accumulation, octal response]

The accepted four-digit response interval in the existing negative-biased alphabet.
-/
theorem octal (z : ℤ) : (-2340 ≤ z ∧ z ≤ 1755) ↔
    ∃ a b c d : ℤ, (-4 ≤ a ∧ a ≤ 3) ∧ (-4 ≤ b ∧ b ≤ 3) ∧ (-4 ≤ c ∧ c ≤ 3) ∧
      (-4 ≤ d ∧ d ≤ 3) ∧ z = a + 8*b + 64*c + 512*d := by
  constructor
  · intro h
    have e : -292 ≤ (z+2340)%512 - 292 ∧ (z+2340)%512 - 292 ≤ 219 := by omega
    obtain ⟨a,b,c,ha,hb,hc,eq⟩ := (Selector.octal _).mp e
    exact ⟨a,b,c,(z+2340)/512-4,ha,hb,hc,by omega⟩
  · rintro ⟨a,b,c,d,ha,hb,hc,hd,eq⟩
    omega

/--
id: F0130
from: [I0072, F0047, F0120, F0129]
keywords: [packed pair, signed accumulation, overflow probability]

Conditioned on positions, a fixed honest coordinate has at most
31 times 256 sign contributions of magnitude two. All outputs may share
signs, but each sign's combined weight must obey the energy cap.
-/
theorem overflow {I J : Type*} [Fintype I] [DecidableEq I] [Fintype J]
    (w : J → I → ℝ) (count : Fintype.card J ≤ 2^24)
    (energy : ∀ j, ∑ i, w j i ^ 2 ≤ 256*31*4) (bad : Finset (I → Bool))
    (large : ∀ s ∈ bad, ∃ j, 1756 ≤ |Fold.signed (w j) s|) :
    (bad.card : ℝ) * 2^44 ≤ Fintype.card (I → Bool) := by
  have h := Fold.joint_tail w (by norm_num) (by norm_num) energy bad large
  have cap : (Fintype.card J : ℝ) ≤ 2^24 := by exact_mod_cast count
  have num : (2:ℝ)^69 ≤ Real.exp (1756^2 / (2 * (256*31*4))) := by
    calc
      _ ≤ (2.71:ℝ)^48 := by norm_num
      _ ≤ Real.exp 1 ^ 48 := by
        have h1 : (2.71:ℝ) ≤ Real.exp 1 := by linarith [Real.exp_one_gt_d9]
        gcongr
      _ ≤ _ := by rw [← Real.exp_nat_mul]; gcongr; norm_num
  refine (mul_le_mul_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2^44)).trans ?_
  rw [neg_div, Real.exp_neg]
  calc
    _ ≤ 2^24 * (2 * (Fintype.card (I → Bool) : ℝ) * ((2:ℝ)^69)⁻¹) * 2^44 := by gcongr
    _ = _ := by ring

end Akita.PairAcc
