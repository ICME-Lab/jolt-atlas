import Akita.Fold
import Akita.Parity
import Mathlib.Algebra.Module.BigOperators

/-! Exact integer arithmetic and substitution of sparse or repeated values.
A linear read may include all of a fold's response-dependent checks. -/

namespace Akita.Sparse
open Finset

def low (w : ℤ) := (w + 128) % 256 - 128
def high (w : ℤ) := (w + 128) / 256

/--
id: F0065
from: [I0038, I0053]
keywords: [sparse correction, weight encoding, balanced byte]

Arithmetic of a balanced byte, including the negative tie at -128.
-/
theorem split (w : ℤ) :
    (-128 ≤ low w ∧ low w ≤ 127) ∧ w = low w + 256 * high w := by
  unfold low high
  omega

variable {J I : Type*} [Fintype J]

/--
id: F0066
from: [I0053, F0065]
keywords: [sparse correction, weight encoding, high digits, dot product]

Apply corrections only at nonzero high digits, before any rounding.
The input can be an activation, a query weight, or a signed limb.
-/
theorem sparse_dot (x w : J → ℤ) :
    (∑ j, x j * w j) = (∑ j, x j * low (w j)) +
      256 * ∑ j with high (w j) ≠ 0, x j * high (w j) := by
  have drop : (∑ j with high (w j) ≠ 0, x j * high (w j)) =
      ∑ j, x j * high (w j) := by
    rw [sum_filter]
    exact sum_congr rfl fun j _ => by by_cases e : high (w j) = 0 <;> simp [e]
  rw [drop, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  calc
    x j * w j = x j * (low (w j) + 256 * high (w j)) := congrArg _ (split (w j)).2
    _ = _ := by ring

/--
id: F0067
from: [I0053, I0061, F0065]
keywords: [sparse correction, weight encoding, modular read]

Apply an arbitrary modular linear read to exactly the same integer digits.
-/
theorem public_read {A : Type*} [CommRing A] (x : J → A) (w : J → ℤ) :
    (∑ j, x j * (w j : A)) = (∑ j, x j * (low (w j) : A)) +
      256 * ∑ j with high (w j) ≠ 0, x j * (high (w j) : A) := by
  rw [sum_filter, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have h := congrArg (fun n : ℤ => (n : A)) (split (w j)).2
  push_cast at h
  by_cases e : high (w j) = 0
  · simp [e] at h ⊢
    rw [h]
  · rw [if_pos e, h]
    ring

/--
id: F0068
from: [I0055, I0060, F0057]
keywords: [sparse correction, weight encoding, binary sign]

A registered absolute magnitude with a balanced binary sign digit
bounds all attainable responses. The sign is allowed to vary per branch.
-/
theorem sign_response (w : I → J → ℤ) (hw : ∀ i j, |w i j| ≤ 2)
    (m b : J → ℤ) (bits : ∀ j, b j = -1 ∨ b j = 0) (i : I) :
    |Parity.measure w (fun j => m j * (1 + 2 * b j)) i| ≤ 2 * ∑ j, |m j| := by
  apply Parity.cap w _ (fun j => |m j|) hw
  intro j
  rcases bits j with h|h <;> simp [h]

variable {R X Y : Type*} [CommRing R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y]

/--
id: F0069
from: [I0054, I0058, F0005]
keywords: [sparse correction, weight encoding, repeated values]

Collapse repeated occurrences before taking a linear response.
The original challenges are still drawn on the original rows.
-/
theorem grouped [Fintype I] [DecidableEq J] (key : I → J) (c : I → R) (x : J → X) :
    Fold.response c (x ∘ key) =
      Fold.response (fun j => ∑ i with key i = j, c i) x := by
  unfold Fold.response
  rw [← sum_fiberwise univ key (fun i => c i • (x ∘ key) i)]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_smul]
  exact sum_congr rfl fun i hi => by rw [Function.comp_apply, (mem_filter.mp hi).2]

/--
id: F0070
from: [I0055, I0060, F0005]
keywords: [sparse correction, weight encoding, affine substitution]

Move all linear reads onto the public columns of a sparse affine code.
No recovery or independence of columns is required.
-/
theorem substitute (H : X →ₗ[R] Y) (base : X) (col : J → X) (a : J → R) :
    H (base + Fold.response a col) = H base + Fold.response a (H ∘ col) := by
  rw [map_add, Fold.map_response]

/--
id: F0071
from: [I0009, I0060, F0068, F0070]
keywords: [sparse correction, weight encoding, witness soundness]

Every accepting coded witness gives an admissible response for the
original checks. Code membership need not imply an honest preimage.
-/
theorem accept (H : X →ₗ[R] Y) (base : X) (col : J → X) (target : Y)
    (codes : Set (J → R)) (admit : Set X)
    (bound : ∀ a ∈ codes, base + Fold.response a col ∈ admit)
    (ok : ∃ a ∈ codes, H base + Fold.response a (H ∘ col) = target) :
    ∃ z ∈ admit, H z = target := by
  obtain ⟨a, ha, h⟩ := ok
  exact ⟨_, bound a ha, (substitute H base col a).trans h⟩

end Akita.Sparse
