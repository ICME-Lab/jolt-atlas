import Akita.HeadImages
import Mathlib.Data.Nat.ModEq
import Mathlib.Order.Interval.Finset.Nat

/-! I0306. Using the actual inner ring for the radix axis of a
bounded matrix product. Unit allocations last for the whole window. -/
namespace Akita.DigitAxis
open Finset
variable {K J P C Z : Type*} [CommRing K] [Fintype J] {m n : ℕ}

/--
id: F2152
from: [I0306, I0296, F2131, E02454]
keywords: [negacyclic ring, fixed stride, digit axis, subring]

One digit step moves by the number of independent lanes. Completing
the whole digit axis would multiply by minus one.
-/
theorem axis (x : K) (s r : ℕ) (wrap : x^(s*r) = -1) : (x^s)^r = -1 := by
  rwa [← pow_mul]

/--
id: F2153
from: [I0306, F2152]
keywords: [address, strided packing, injective index, no wrap]

Below the first wrap, ordinary quotient and remainder recover
the output digit and its lane.
-/
theorem address {i s a b r : ℕ} (lane : i < s) (fit : a+b < r) :
    let z := i+s*a+s*b
    z < s*r ∧ z%s=i ∧ z/s=a+b := by
  have pos : 0 < s := by omega
  have h := Nat.mul_le_mul_left s (show a+b+1 ≤ r by omega)
  simp only [Nat.mul_add, Nat.mul_one] at h
  dsimp
  refine ⟨by omega,?_,?_⟩
  · rw [add_assoc, ← Nat.mul_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lane]
  · rw [add_assoc, ← Nat.mul_add, Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt lane, zero_add]

def diag (w : J → Fin m → K) (u : J → Fin n → K) (h : ℕ) : K :=
  ∑ j, ∑ a, ∑ b, if a.val+b.val=h then w j a * u j b else 0

/--
id: F2154
from: [I0306, F2126, E02404, E02454]
keywords: [radix, digit convolution, matrix product, polynomial evaluation]

The same diagonal sums implement both the integer product and
its polynomial encoding. This identity uses no reduction of a high power.
-/
theorem convolution (w : J → Fin m → K) (u : J → Fin n → K) (z : K) (r : ℕ)
    (fit : m+n ≤ r+1) :
    (∑ h ∈ range r, z^h * diag w u h) =
      ∑ j, (∑ a, z^a.val * w j a) * (∑ b, z^b.val * u j b) := by
  simp only [diag, sum_mul]
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  have ok : a.val + b.val < r := by omega
  simp [mul_ite, ok, pow_add]
  ring

/--
id: F2155
from: [I0306, F2131, F2153, F2154, E02454]
keywords: [inner image, digit convolution, linear map, public input, ordinary commitment]

Store only one aligned image per column in a block. Each polynomial
in the block has one lane per residue and the same radix stride.
-/
theorem image [AddCommGroup Z] [Module K Z] (A : (P → K) →ₗ[K] Z)
    (outer : Z → C) (x : K) (s r : ℕ) (fit : m+n ≤ r+1)
    (w : P → Fin s → J → Fin m → K) (u : J → Fin n → K) :
    outer (∑ j, (∑ b, (x^s)^b.val * u j b) •
      A (fun p => ∑ i, x^i.val * ∑ a, (x^s)^a.val * w p i j a)) =
    outer (A (fun p => ∑ i, x^i.val *
      ∑ h ∈ range r, (x^s)^h * diag (w p i) u h)) := by
  rw [DerivedCommitment.ringImage A outer (fun (j : J) p => ∑ i, x^i.val * ∑ a, (x^s)^a.val * w p i j a)
    (fun j => ∑ b, (x^s)^b.val * u j b)]
  congr 2
  funext p
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    convolution _ _ _ _ fit]
  simp_rw [mul_sum (s := (univ : Finset (Fin s)))]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun j _ => ?_
  ring

/--
id: F2156
from: [I0306, F2154]
keywords: [integer decoder, signed digits, positional radix, recomposition]

No field values or modular quotients are needed for exact decoding
of these bounded integer coefficients.
-/
theorem integer (w : J → Fin m → ℤ) (u : J → Fin n → ℤ) (base : ℤ) (r : ℕ)
    (fit : m+n ≤ r+1) (v y : J → ℤ)
    (hw : ∀ j, ∑ a, base^a.val * w j a = v j)
    (hu : ∀ j, ∑ b, base^b.val * u j b = y j) :
    (∑ h ∈ range r, base^h * diag w u h) = ∑ j, v j * y j := by
  rw [convolution w u base r fit]
  simp only [hw,hu]

def window (d : ℕ → ℕ) (count len h : ℕ) :=
  (range count).filter fun i => d i ≤ h ∧ h < d i + len

/--
id: F2157
from: [I0306, F2129, E02454]
keywords: [interval coloring, peak overlap, cyclic allocation, sliding window]

Order all unit contributions by starting degree. Two active units
cannot reuse one slot modulo the maximum simultaneous occupancy.
-/
theorem cyclic {d : ℕ → ℕ} (sorted : Monotone d) (count len h width : ℕ)
    (cap : #(window d count len h) ≤ width) :
    Set.InjOn (fun i => i%width) (window d count len h : Set ℕ) := by
  have step (i j : ℕ) (hi : i ∈ window d count len h)
      (hj : j ∈ window d count len h) (lt : i < j)
      (eq : i ≡ j [MOD width]) : False := by
    simp only [window,mem_filter,mem_range] at hi hj
    have sub : Icc i j ⊆ window d count len h := by
      intro u hu
      obtain ⟨l,r⟩ := mem_Icc.mp hu
      have := sorted l
      have := sorted r
      simp only [window,mem_filter,mem_range]
      omega
    have size := (card_le_card sub).trans cap
    rw [Nat.card_Icc] at size
    have := eq.add_le_of_lt lt
    omega
  intro i hi j hj he
  rcases lt_trichotomy i j with lt|eq|lt
  · exact (step i j hi hj lt he).elim
  · exact eq
  · exact (step j i hj hi lt he.symm).elim

/--
id: F2158
from: [I0306, F2129, F2157, E02454]
keywords: [copy count, interval coloring, aligned copies, peak mass, shared shifts]

For equal-length digit windows, the peak test is necessary and
sufficient for assigning every unit to one copy for its entire lifetime.
-/
theorem copies {d : ℕ → ℕ} (sorted : Monotone d) (count len k slots : ℕ)
    (kp : 0 < k) (sp : 0 < slots) :
    (∃ c : ℕ → ℕ, (∀ i, c i < k) ∧
      ∀ h a, #{i ∈ window d count len h | c i = a} ≤ slots) ↔
      ∀ h, #(window d count len h) ≤ k*slots := by
  constructor
  · rintro ⟨c,lt,cap⟩ h
    have map : (window d count len h : Set ℕ).MapsTo c (range k) :=
      fun i _ => mem_range.mpr (lt i)
    rw [card_eq_sum_card_fiberwise map]
    exact (sum_le_sum (fun a _ => cap h a)).trans (by simp)
  · intro peak
    let addr := fun i : ℕ => i % (k*slots)
    let part := fun i => addr i / slots
    refine ⟨part, fun i => (Nat.div_lt_iff_lt_mul sp).mpr
      (Nat.mod_lt _ (Nat.mul_pos kp sp)),fun h a => ?_⟩
    have inj := cyclic sorted count len h (k*slots) (peak h)
    rw [← card_range slots]
    apply card_le_card_of_injOn (fun i => addr i % slots)
      (fun _ _ => mem_range.mpr (Nat.mod_lt _ sp))
    intro i hi j hj he
    obtain ⟨hi,ei⟩ := mem_filter.mp hi
    obtain ⟨hj,ej⟩ := mem_filter.mp hj
    apply inj hi hj
    change addr i = addr j
    have hd : addr i / slots = addr j / slots := ei.trans ej.symm
    have hm : addr i % slots = addr j % slots := he
    exact (Nat.mod_add_div (addr i) slots).symm.trans
      (by rw [hd, hm, Nat.mod_add_div])

/--
id: F2159
from: [I0306, F2128, F2158]
keywords: [signed coefficient, unit contribution, digit expansion, triangle inequality]

The interval capacity controls the magnitude after multiplication
by arbitrary signed input digits, even if many units use one digit.
-/
theorem mass (s : Finset ℕ) (v : ℕ → ℤ) (slots c M : ℕ)
    (size : #s ≤ slots) (fit : slots*c ≤ M) (box : ∀ i ∈ s, |v i| ≤ (c:ℤ)) :
    |∑ i ∈ s, v i| ≤ (M:ℤ) := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum box).trans ?_)
  simp only [sum_const, nsmul_eq_mul]
  exact_mod_cast (Nat.mul_le_mul_right c size).trans fit

/--
id: F2160
from: [I0306, F2152, F2156]
keywords: [negacyclic alias, radix evaluation, wrap obstruction, ambiguity]

A wrapped highest monomial and a constant can have the same
image but different integer decodings.
-/
theorem aliasing (x : K) (r : ℕ) (pos : 0 < r)
    (wrap : x^r = -1) (base : ℕ) :
    x^(r-1)*x = -1 ∧ (base:ℤ)^(r-1)*base ≠ -1 := by
  rw [← pow_succ, Nat.sub_add_cancel pos, wrap]
  exact ⟨rfl,by have : 0 ≤ (base:ℤ)^(r-1)*base := by positivity
                omega⟩

end Akita.DigitAxis
