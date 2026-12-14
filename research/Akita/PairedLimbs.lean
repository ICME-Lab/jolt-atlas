import Akita.GateFold
import Akita.PackedResponse

/-! Move the top bit of each centered remainder into two base-four lanes per piece.
All claims about extracting the bits are local to a Boolean row. -/

namespace Akita.PairedLimbs
open Finset Polynomial

variable {F : Type*} [Field F]

def code (x y : F) := x + 2*y + 3
def vanishes (u : F) := u*(u-1)*(u-2)*(u-3)
def high (u : F) := u*(u-1)*(7-2*u)/6-1
def low (u : F) := u-3-2*high u
def bit (x : F) := x = -1 ∨ x = 0

/--
id: F0394
from: [I0115]
keywords: [paired high limbs, four-symbol encoding, range polynomial]

The existing four-symbol range polynomial has precisely the permitted roots.
-/
theorem roots (u : F) : vanishes u = 0 ↔ u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by
  simp only [vanishes, mul_eq_zero, sub_eq_zero, or_assoc]

/--
id: F0395
from: [I0115, F0394]
keywords: [paired high limbs, four-symbol encoding, signed decoding]

Encoding two signed high limbs and decoding the local cell recovers both limbs.
-/
theorem decode (h : (6 : F) ≠ 0) (x y : F) (a : bit x) (b : bit y) :
    vanishes (code x y) = 0 ∧ low (code x y) = x ∧ high (code x y) = y := by
  rcases a with rfl | rfl <;> rcases b with rfl | rfl <;>
    unfold vanishes low high code <;> refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

/--
id: F0396
from: [I0115, F0394, F0395]
keywords: [paired high limbs, four-symbol encoding, binary representation]

Every allowed cell has a signed binary explanation, including for dishonest witnesses.
-/
theorem allowed (h : (6 : F) ≠ 0) (u : F) (a : vanishes u = 0) :
    bit (low u) ∧ bit (high u) ∧ code (low u) (high u) = u := by
  have ok (x y : F) (p : bit x) (q : bit y) :
      bit (low (code x y)) ∧ bit (high (code x y)) ∧
      code (low (code x y)) (high (code x y)) = code x y := by
    obtain ⟨_, e, f⟩ := decode h x y p q
    rw [e, f]
    exact ⟨p,q,rfl⟩
  have n : bit (-1:F) := Or.inl rfl
  have z : bit (0:F) := Or.inr rfl
  rcases (roots u).mp a with rfl | rfl | rfl | rfl
  · rw [show (0:F) = code (-1) (-1) by unfold code; ring]
    exact ok _ _ n n
  · rw [show (1:F) = code 0 (-1) by unfold code; ring]
    exact ok _ _ z n
  · rw [show (2:F) = code (-1) 0 by unfold code; ring]
    exact ok _ _ n z
  · rw [show (3:F) = code 0 0 by unfold code; ring]
    exact ok _ _ z z

/--
id: F0397
from: [I0115]
keywords: [paired high limbs, four-symbol encoding, centered octal]

The physical cell is already a centered octal Akita digit.
-/
theorem short (x y : ℤ) (a : x = -1 ∨ x = 0) (b : y = -1 ∨ y = 0) :
    -4 ≤ x + 2*y + 3 - 4 ∧ x + 2*y + 3 - 4 ≤ -1 := by omega

/--
id: F0398
from: [I0115, F0395]
keywords: [paired high limbs, four-symbol encoding, weighted terms]

Combine the two independently weighted linear terms using a single cubic and one linear term.
-/
theorem weight (u a b : F) :
    a * low u + b * high u = a * (u-3) + (b-2*a) * high u := by
  unfold low
  ring

/--
id: F0399
from: [I0115, F0395, F0398]
keywords: [paired high limbs, four-symbol encoding, cubic transfer]

Recover the weighted sum for arbitrary operation, token and column selectors.
-/
theorem transfer {I : Type*} (s : Finset I) (x y a b : I → F) (h : (6:F) ≠ 0)
    (hx : ∀ i ∈ s, bit (x i)) (hy : ∀ i ∈ s, bit (y i)) :
    ∑ i ∈ s, (a i * x i + b i * y i) =
    ∑ i ∈ s, (a i * (code (x i) (y i)-3) + (b i-2*a i) * high (code (x i) (y i))) := by
  refine sum_congr rfl fun i hi => ?_
  obtain ⟨_, ex, ey⟩ := decode h _ _ (hx i hi) (hy i hi)
  rw [← weight, ex, ey]

/--
id: F0400
from: [I0115, F0399]
keywords: [paired high limbs, four-symbol encoding, interpolation counterexample]

Applying extraction to an interpolated cell can change the claimed value.
-/
theorem notAffine :
    high ((0+2)/2 : ℚ) ≠ (high (0:ℚ) + high 2)/2 := by norm_num [high]

/--
id: F0401
from: [I0115, F0395]
keywords: [paired high limbs, four-symbol encoding, degree lower bound]

On this encoding no quadratic gives the high limb on all four symbols in odd characteristic.
-/
theorem noQuadratic (h : (2 : F) ≠ 0) (a b c : F) :
    ¬ (c = -1 ∧ a + b + c = -1 ∧ 4*a + 2*b + c = 0 ∧ 9*a + 3*b + c = 0) := by
  rintro ⟨e0,e1,e2,e3⟩
  apply h
  linear_combination e3 - 3 * e2 + 3 * e1 - e0

private theorem plus {p q : F[X]} {a b : ℕ} (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p+q).natDegree ≤ max a b := (natDegree_add_le _ _).trans (max_le_max x y)

private theorem minus {p q : F[X]} {a b : ℕ} (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p-q).natDegree ≤ max a b := (natDegree_sub_le _ _).trans (max_le_max x y)

private theorem times {p q : F[X]} {a b : ℕ} (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p*q).natDegree ≤ a+b := natDegree_mul_le.trans (Nat.add_le_add x y)

/--
id: F0402
from: [I0115, F0228, F0398]
keywords: [paired high limbs, four-symbol encoding, degree budget]

The cubic transfer and gated four-symbol test fit the existing individual degree bound.
-/
theorem cap (u a b w : F[X]) (hu : u.natDegree ≤ 1) (ha : a.natDegree ≤ 1)
    (hb : b.natDegree ≤ 1) (hw : w.natDegree ≤ 1) :
    let y := u*(u-C 1)*(C 7-C 2*u)*C ((6:F)⁻¹)-C 1
    let d := a*(u-C 3)+b*y
    let test := w*(u*(u-C 1)*(u-C 2)*(u-C 3))
    d.natDegree ≤ 4 ∧ test.natDegree ≤ 5 ∧ (d+test).natDegree ≤ 9 := by
  have z (x : F) : (C x).natDegree ≤ 0 := by simp
  have k := times hu (minus hu (z 1))
  have y := minus (times (times k (minus (z 7) (times (z 2) hu))) (z ((6:F)⁻¹))) (z 1)
  have d := plus (times ha (minus hu (z 3))) (times hb y)
  have v := times hw (times (times k (minus hu (z 2))) (minus hu (z 3)))
  exact ⟨d,v,(plus d v).trans (by decide)⟩

/--
id: F0403
from: [I0115, I0111]
keywords: [paired high limbs, four-symbol encoding, table capacity]

All admissible requests fit three low-limb tables and three expanded gate tables.
-/
theorem capacity (T R : ℕ) (ht : T ≤ 27) (hr : R ≤ 12) :
    28*T*(9*3+3*5)+149*9*R ≤ 47844 ∧ 47844 ≤ 3*16384 ∧
    28*T ≤ 3*256 ∧ 3*(19+2) < 64 ∧ 3*2*2 = 12 := by omega

/--
id: F0404
from: [I0115, F0403]
keywords: [paired high limbs, four-symbol encoding, token address]

The token and layer index fits the three pieces and recovers both original indices.
-/
theorem fits (l t T : ℕ) (hl : l < 28) (ht : t < T) (hT : T ≤ 27) :
    let i := l*T+t
    i/256 < 3 ∧ i%256 < 256 ∧ i/T = l ∧ i%T = t := by
  have h : l*T+t < 28*T := by
    calc l*T+t < l*T+T := by omega
         _ = (l+1)*T := by ring
         _ ≤ 28*T := Nat.mul_le_mul_right T hl
  dsimp
  refine ⟨by omega, by omega, ?_, ?_⟩
  · rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt ht]
    omega
  · rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht]

/--
id: F0405
from: [I0115, F0392]
keywords: [paired high limbs, four-symbol encoding, shared shift]

The new right-hand layout also shares a sign and a shift across adjacent coefficients.
-/
theorem strideFour (i k j : ℕ) (hk : 2*k < 4) (hi : i<128) (hj : j<128) :
    2*k+1 < 4 ∧ (4*i+2*k < 4*j ↔ 4*i+2*k+1 < 4*j) ∧
    (4*i+2*k+1+4*128-4*j)%(4*128) = (4*i+2*k+4*128-4*j)%(4*128)+1 := by omega

end Akita.PairedLimbs
