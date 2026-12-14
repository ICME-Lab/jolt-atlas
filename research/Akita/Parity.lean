import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-! Binary elimination on the registered support of a short response.
First lift from the odd characteristic. Parity is only taken over integers. -/

namespace Akita.Parity
open Function

variable {I J : Type*} [Fintype J] (w : I → J → ℤ)

def measure (x : J → ℤ) (i : I) : ℤ := ∑ j, w i j * x j

def binary (x : J → ZMod 2) (i : I) : ZMod 2 := ∑ j, (w i j : ZMod 2) * x j

/--
id: F0057
from: [I0055, I0056, I0057]
keywords: [parity decoding, lossless recovery, magnitude bound]

A public absolute envelope bounds every legal response, including
assignments that are not the model owner's intended digits.
-/
theorem cap (x m : J → ℤ) (hw : ∀ i j, |w i j| ≤ 2) (hx : ∀ j, |x j| ≤ m j) (i : I) :
    |measure w x i| ≤ 2 * ∑ j, m j := by
  rw [measure, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [abs_mul]
  exact mul_le_mul (hw i j) (hx j) (abs_nonneg _) (by decide)

/--
id: F0058
from: [I0042, I0057]
keywords: [parity decoding, lossless recovery, modular wraparound]

Two bounded candidates with the same field residue coincide as integers.
-/
theorem no_wrap {p : ℕ} {a b M : ℤ} (ha : |a| ≤ M) (hb : |b| ≤ M) (small : 2 * M < p)
    (h : (a : ZMod p) = (b : ZMod p)) : a = b := by
  have hd := (ZMod.intCast_eq_intCast_iff_dvd_sub a b p).mp h
  rw [abs_le] at ha hb
  exact (sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hd (by omega))).symm

variable (decode : (I → ZMod 2) → J → ZMod 2)

def peel (z : I → ℤ) : J → ℤ := fun j => (decode (fun i => (z i : ZMod 2)) j).val

def liftBits : ℕ → (I → ℤ) → J → ℤ
  | 0, _ => 0
  | n + 1, z =>
    let d := peel decode z
    let rest := fun i => (z i - measure w d i) / 2
    fun j => d j + 2 * liftBits n rest j

private theorem affine (x b : J → ℤ) (r : ℤ) (hr : r ≠ 0) :
    (fun i => (measure w (fun j => b j + r * x j) i - measure w b i) / r) =
      measure w x := by
  funext i
  unfold measure
  rw [← Finset.sum_sub_distrib]
  apply Int.ediv_eq_of_eq_mul_left hr
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/--
id: F0059
from: [I0057]
keywords: [parity decoding, lossless recovery, binary left inverse]

A single binary left inverse recovers every bit plane, by subtraction
and exact division, for every input in the unsigned box.
-/
theorem lift_correct (inv : LeftInverse decode (binary w)) (n : ℕ) (x : J → ℤ)
    (hx : ∀ j, 0 ≤ x j ∧ x j < 2^n) : liftBits w decode n (measure w x) = x := by
  induction n generalizing x with
  | zero =>
    funext j
    have h := hx j
    rw [pow_zero] at h
    change 0 = x j
    omega
  | succ n ih =>
    have par : (fun i => (measure w x i : ZMod 2)) = binary w (fun j => (x j : ZMod 2)) := by
      funext i
      simp only [measure, binary, Int.cast_sum, Int.cast_mul]
    let d := peel decode (measure w x)
    let q := fun j => x j / 2
    have digit (j : J) : d j = x j % 2 := by
      dsimp only [d, peel]
      rw [par, inv _, ZMod.val_intCast]
      rfl
    have split : x = (fun j => d j + 2 * q j) := by
      funext j
      rw [digit]
      exact (Int.emod_add_mul_ediv _ _).symm
    have rest : (fun i => (measure w x i - measure w d i) / 2) = measure w q := by
      conv => lhs; ext i; arg 1; lhs; arg 2; rw [split]
      exact affine w q d 2 (by decide)
    have hq (j : J) : 0 ≤ q j ∧ q j < 2^n := by
      have h := hx j
      rw [pow_succ] at h
      unfold q
      omega
    rw [liftBits]
    change (fun j => d j + 2 * liftBits w decode n
      (fun i => (measure w x i - measure w d i) / 2) j) = x
    rw [rest, ih q hq]
    exact split.symm

/--
id: F0060
from: [I0057, F0059]
keywords: [parity decoding, lossless recovery, affine digits]

Apply the same decoder to affine digits. With r=2 and b=-1 one bit
recovers signs. With r=1 and b=-8 four bits recover signed nibbles.
-/
theorem affine_correct (inv : LeftInverse decode (binary w)) (n : ℕ)
    (x b : J → ℤ) (r : ℤ) (hr : r ≠ 0) (hx : ∀ j, 0 ≤ x j ∧ x j < 2^n) :
    liftBits w decode n (fun i =>
      (measure w (fun j => b j + r * x j) i - measure w b i) / r) = x := by
  rw [affine w x b r hr, lift_correct w decode inv n x hx]

/--
id: F0061
from: [I0052, I0054, I0057, F0054, F0057, F0058, F0060]
keywords: [parity decoding, lossless recovery, residue ring]

A deterministic lossless test over the original residue ring. No
uniformity assumption on a challenge sequence is used.
-/
theorem lossless (rank : Injective (binary w)) (p : ℕ) (n : ℕ)
    (b m : J → ℤ) (r : ℤ) (hr : r ≠ 0) (hw : ∀ i j, |w i j| ≤ 2)
    (small : 4 * (∑ j, m j) < p) :
    Set.InjOn (fun x : J → ℤ => fun i =>
      (measure w (fun j => b j + r * x j) i : ZMod p))
      {x | ∀ j, (0 ≤ x j ∧ x j < 2^n) ∧ |b j + r * x j| ≤ m j} := by
  intro x hx y hy h
  have eq : measure w (fun j => b j + r * x j) = measure w (fun j => b j + r * y j) := by
    funext i
    exact no_wrap (cap w _ m hw (fun j => (hx j).2) i)
      (cap w _ m hw (fun j => (hy j).2) i) (by omega) (congrFun h i)
  have inv := Function.leftInverse_invFun rank
  exact (affine_correct w _ inv n x b r hr (fun j => (hx j).1)).symm.trans
    (by rw [eq]; exact affine_correct w _ inv n y b r hr (fun j => (hy j).1))

end Akita.Parity
