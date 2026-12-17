import Akita.DiscreteRadius
import Akita.DeferredUpdates

/-! I0576. One changed projection entry. A direction can stay unchanged
even when the first passing divisor moves. -/
namespace Akita.OneWeight
open Finset LowEnergy DiscreteRadius
open RadiusCrossing (rn nearest)

/--
id: F3860
from: [I0576, F3561, E04053]
keywords: [one weight, projection, integer update, point correction]

A single cell changes one output by exactly the corresponding input
times the increment. Apply in either direction for a point correction.
-/
theorem cell {I J : Type*} [Fintype I] [DecidableEq I] [DecidableEq J]
    {A : Type*} [CommRing A] (w : J → I → A) (u : I → A)
    (k : I) (c j : J) (z : A) :
    (∑ i, u i * (w j i + if j = c ∧ i = k then z else 0)) =
      (∑ i, u i * w j i) + if j = c then u k * z else 0 := by
  rw [show (∑ i, u i * (w j i + if j = c ∧ i = k then z else 0)) =
    (∑ i, u i * w j i) + ∑ i, u i * (if j = c ∧ i = k then z else 0) by
      simp only [mul_add, sum_add_distrib]]
  by_cases h : j = c <;> simp [h]

/--
id: F3861
from: [I0575, I0576, O0276, E04054]
keywords: [asymmetric quantization, zero point, signed storage, exact grid]

A change of integer origin by 448 fits all observed O coefficients
inside twelve signed bits without a change of scale.
-/
theorem center (w : ℤ) (h : -2432 ≤ w ∧ w ≤ 1536) :
    -2048 ≤ w+448 ∧ w+448 < 2048 ∧ w+448-448 = w := by omega

/--
id: F3862
from: [I0576, F3861, F3855, E04054]
keywords: [affine storage, zero point, factorized correction, arbitrary direction]

Recenter one rectangular table including its logical padding.
The correction separates at arbitrary projected directions.
-/
theorem offset {I J A : Type*} [Fintype I] [Fintype J] [CommRing A]
    (p : I → A) (c : J → A) (w : I → J → A) (z : A) :
    (∑ i, ∑ j, p i*c j*(w i j+z)) =
      (∑ i, ∑ j, p i*c j*w i j) + (∑ i, p i)*(∑ j, c j)*z := by
  simp only [sum_mul, mul_sum, mul_add, sum_add_distrib]
  congr 1
  rw [sum_comm]

def move (x : Row) (k : Fin 1024) (z : ℤ) : Row :=
  fun j => if j = k then x j+z else x j

def gain (a d : ℤ) := a^2-(a-d*rn a d)^2

/--
id: F3863
from: [I0521, I0576, F3499, F3860, E04055]
keywords: [single channel, integer score, rounding sensitivity, residual]

At a fixed divisor only one term of the maximized score can change.
The maximizing integer at that coordinate is allowed to change.
-/
theorem shift (x : Row) (k : Fin 1024) (E R d z : ℤ) :
    level (move x k z) E R d = level x E R d + (gain (x k+z) d - gain (x k) d) := by
  have f (y : Row) : level y E R d = (∑ j, gain (y j) d) + E - d^2*R^2 := by
    simp only [level, score, Residue.energy, error, code, gain, sum_sub_distrib]
    ring
  rw [f, f]
  have t : (∑ j, (gain (move x k z j) d - gain (x j) d)) = gain (x k+z) d - gain (x k) d := by
    rw [sum_eq_single k]
    · simp [move]
    · intro j _ h
      simp [move,h]
    · simp
  rw [sum_sub_distrib] at t
  omega

/--
id: F3864
from: [I0576, F3039, F3863, E04055]
keywords: [rounding cell, discrete score, linear response, perturbation]

Inside one rounding interval the same change is a linear increment.
-/
theorem affine (x : Row) (k : Fin 1024) (E R d z : ℤ) (hd : 0 < d)
    (within : -d ≤ 2*(x k+z-d*code x d k) ∧ 2*(x k+z-d*code x d k) < d) :
    level (move x k z) E R d = level x E R d + 2*d*code x d k*z := by
  rw [shift]
  unfold gain
  rw [(nearest _ _ _ hd).mpr within]
  unfold code
  ring

/--
id: F3865
from: [I0521, I0522, I0576, F3039, E04055]
keywords: [direction interval, varying divisor, fixed code, half tie]

With the row fixed, all positive divisors giving one prescribed
nearest vector form an interval even for negative coordinates.
-/
theorem interval (x h : Row) (l d u : ℤ) (hl : 0 < l) (ld : l ≤ d) (du : d ≤ u)
    (a : code x l = h) (b : code x u = h) : code x d = h := by
  funext i
  apply (nearest _ _ _ (hl.trans_le ld)).mpr
  have p := (nearest _ _ _ hl).mp (congrFun a i)
  have q := (nearest _ _ _ ((hl.trans_le ld).trans_le du)).mp (congrFun b i)
  constructor
  · rcases le_total 0 (2*h i-1) with t|t
    · linarith only [q.1, mul_le_mul_of_nonneg_left du t]
    · linarith only [p.1, mul_le_mul_of_nonpos_left ld t]
  · rcases le_total 0 (2*h i+1) with t|t
    · linarith only [p.2, mul_le_mul_of_nonneg_left ld t]
    · linarith only [q.2, mul_le_mul_of_nonpos_left du t]

/--
id: F3866
from: [I0521, I0522, I0576, F3499, F3501, F3865, E04055]
keywords: [first passing divisor, direction stability, threshold crossing, interval endpoints]

For the actual first passing divisor, the two sides of the direction
interval test equality of the code. The lower condition is vacuous at
the first grid point.
-/
theorem keeps (x h : Row) (E R l d u : ℤ) (grid : Set ℤ)
    (he : 0 ≤ E) (hr : 0 < R) (pos : ∀ t ∈ grid, 0 < t)
    (ld : l ∈ grid) (dd : d ∈ grid) (ud : u ∈ grid)
    (a : code x l = h) (b : code x u = h)
    (ends : ∀ t ∈ grid, code x t = h → l ≤ t ∧ t ≤ u)
    (pass : level x E R d ≤ 0)
    (firstPass : ∀ t ∈ grid, t < d → 0 < level x E R t) :
    code x d = h ↔ level x E R u ≤ 0 ∧ ∀ t ∈ grid, t < l → 0 < level x E R t := by
  constructor
  · intro hd
    obtain ⟨left,right⟩ := ends d dd hd
    refine ⟨?_, fun t ht tl => firstPass t ht (tl.trans_le left)⟩
    rcases right.eq_or_lt with e|e
    · exact e ▸ pass
    have p := (largest x (code x u) E R d (pos d dd)).trans pass
    have q := decreases x (code x u) E R d u he hr (pos d dd) e
    exact le_of_mul_le_mul_left (q.le.trans (mul_nonpos_of_nonneg_of_nonpos (pos u ud).le p)
      |>.trans_eq (mul_zero d).symm) (pos d dd)
  · rintro ⟨hu,p⟩
    have t : l ≤ d := le_of_not_gt fun dl => (p d dd dl).not_ge pass
    have v : d ≤ u := le_of_not_gt fun ud' => (firstPass u ud ud').not_ge hu
    exact interval x h l d u (pos l ld) t v a b

/--
id: F3867
from: [I0529, I0559, I0576, F3770, F3860, F3866, E04055]
keywords: [residual carry, exact normalized trajectory, all positions, causal update]

An array can contain all positions in a history. If every stage
sees the same direction on the translated original states, the
translation persists through every skip addition.
-/
theorem through {A H : Type*} [AddCommGroup A] (x y : ℕ → A) (z : A)
    (read : ℕ → A → H) (add : ℕ → H → A) (n : ℕ)
    (init : y 0 = x 0+z)
    (orig : ∀ i < n, x (i+1) = x i + add i (read i (x i)))
    (alt : ∀ i < n, y (i+1) = y i + add i (read i (y i)))
    (same : ∀ i < n, read i (x i+z) = read i (x i)) :
    ∀ i ≤ n, y i = x i + z := by
  intro i
  induction i with
  | zero => exact fun _ => init
  | succ i ih =>
    intro h
    have p : i < n := h
    rw [alt i p, orig i p, ih p.le, same i p]
    abel

end Akita.OneWeight
