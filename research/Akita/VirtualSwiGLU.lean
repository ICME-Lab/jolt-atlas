import Akita.CoupledRounding
import Akita.HeadBudget

/-! I0443. Deferred feed-forward rounding with only projected lookup
weights. All hidden addresses and both linear branches are virtual. -/
namespace Akita.VirtualSwiGLU
open Finset
variable {I J K L : Type*} [Fintype I] [Fintype J] [Fintype K] [Fintype L]
variable {F : Type*} [CommRing F]

/--
id: F3018
from: [I0443, I0425, E03120]
keywords: [RMS gain, diagonal scaling, preconditioning, feed forward]

An exact diagonal redistribution before quantization preserves an
arbitrary column of either input projection. -/
theorem gain (x g c w : L → F) (a : L → F) (h : ∀ i, c i*a i = g i) :
    ∑ i, (x i*c i)*(a i*w i) = ∑ i, (x i*g i)*w i := by
  refine sum_congr rfl fun i _ => ?_
  rw [← h i]
  ring

/--
id: F3019
from: [I0443, F2884, E03120, E03121]
keywords: [RMS normalization, directed reciprocal, row energy, post attention]

Rounding the normalized row adds at most sixteen units to the
radius at width 1024, even for an inexact downward reciprocal. -/
theorem radius (x y : Fin 1024 → ℝ) (d t S : ℝ)
    (hd : 0 ≤ d) (ht : 0 ≤ t) (hs : 0 ≤ S)
    (root : 4*DeltaEnergy.sq x ≤ d^2) (recip : d*t ≤ 64*S)
    (rounding : ∀ i, |x i*t-y i| ≤ 1/2) : DeltaEnergy.sq y ≤ (32*S+16)^2 := by
  have a := mul_le_mul_of_nonneg_right root (sq_nonneg t)
  have b := pow_le_pow_left₀ (mul_nonneg hd ht) recip 2
  apply HeadBudget.rounded (fun i => x i*t) y (32*S) 16
    (by positivity) (by norm_num) (by norm_num) _ rounding
  unfold DeltaEnergy.sq
  simp only [mul_pow,← sum_mul]
  unfold DeltaEnergy.sq at a
  linarith

/--
id: F3020
from: [I0443, F1114, E03120, E03121]
keywords: [integer Cauchy bound, floor root, raw address, Up projection]

A registered integer ceiling on the floor square root suffices.
No per-occurrence range check of this dot product is required. -/
theorem column (x w : L → ℤ) (R m : ℤ) (hm : 0 ≤ m)
    (row : ∑ i, (x i)^2 ≤ R^2)
    (bound : R^2*(∑ i, (w i)^2) < (m+1)^2) :
    |∑ i, x i*w i| ≤ m := by
  have cs := (sum_mul_sq_le_sq_mul_sq univ x w).trans
    (mul_le_mul_of_nonneg_right row (sum_nonneg fun _ _ => sq_nonneg _))
  have h := cs.trans_lt bound
  by_contra! hn
  have a : m+1 ≤ |∑ i, x i*w i| := by omega
  have b := pow_le_pow_left₀ (by omega : 0 ≤ m+1) a 2
  rw [sq_abs] at b
  exact h.not_ge b

/--
id: F3021
from: [I0443, F2963, F3020, E03116, E03120]
keywords: [activation cap, signed accumulator, output projection, SwiGLU]

For an arbitrary signed activation sequence, bound the whole Down
sum without committing its large input products. -/
theorem envelope (x : L → ℤ) (u : J → L → ℤ) (d a m : J → ℤ)
    (R A : ℤ) (ha : 0 ≤ A) (row : ∑ i, (x i)^2 ≤ R^2)
    (hm : ∀ j, 0 ≤ m j) (cap : ∀ j, |a j| ≤ A)
    (bound : ∀ j, R^2*(∑ i, (u j i)^2) < (m j+1)^2) :
    |∑ j, d j*(a j*(∑ i, x i*u j i))| ≤ A*(∑ j, |d j| * m j) := by
  apply (abs_sum_le_sum_abs _ _).trans
  rw [mul_sum]
  apply sum_le_sum
  intro j _
  rw [abs_mul,abs_mul]
  have h := column x (u j) R (m j) (hm j) row (bound j)
  have t := mul_le_mul (cap j) h (abs_nonneg _) ha
  exact (mul_le_mul_of_nonneg_left t (abs_nonneg (d j))).trans_eq (by ring)

/--
id: F3022
from: [I0443, F2962, E03116, E03119]
keywords: [weighted lookup, projected Down, unit direction, activation sum, virtual SwiGLU]

A single weighted histogram can test the Down projection and a fresh
unweighted activation sum. The activation function is arbitrary. -/
theorem project (g u : I → J → F) (d : J → K → F) (f : F → F)
    (a : I → F) (b : K → F) (r : F) :
    (∑ i, ∑ k, a i*b k*(∑ j, d j k*(f (g i j)*u i j))) +
      r*(∑ i, ∑ j, f (g i j)) =
    ∑ i, ∑ j, (a i*u i j*(∑ k, d j k*b k)+r)*f (g i j) := by
  rw [mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp only [add_mul, sum_add_distrib, mul_sum, sum_mul]
  rw [sum_comm (f:=fun k j => a i * b k * (d j k * (f (g i j) * u i j)))]
  simp only [mul_left_comm,mul_comm]

/--
id: F3023
from: [I0443, E03116, E03119]
keywords: [Boolean product extension, endpoint contraction, virtual Gate, virtual Up]

Separate the two axes at an arbitrary endpoint after applying the
location-dependent coefficients on the Boolean grid. -/
theorem read (x : I → L → F) (w : J → L → F) (a p : I → F)
    (b q : J → F) (r : F) :
    (∑ i, ∑ j, p i*q j*(a i*(∑ l, x i l*w j l)*b j+r)) =
      (∑ l, (∑ i, p i*a i*x i l)*(∑ j, q j*b j*w j l)) +
      r*(∑ i, p i)*(∑ j, q j) := by
  simp only [mul_add, sum_add_distrib, sum_mul, mul_sum]
  have exchange (v : L → J → I → F) :
      (∑ l, ∑ j, ∑ i, v l j i) = ∑ i, ∑ j, ∑ l, v l j i := by
    rw [sum_comm, sum_comm (f:=fun i j => ∑ l, v l j i)]
    exact sum_congr rfl fun _ _ => sum_comm
  rw [exchange (fun l j i => p i*a i*x i l*(q j*b j*w j l)),
      sum_comm (f:=fun j i => r*p i*q j)]
  simp only [mul_left_comm,mul_comm]

/--
id: F3024
from: [I0443, I0180, E03119]
keywords: [missing address, unit direction, cancellation, bad challenge]

For any fixed fiber of nonzero cardinality in the field there is at
most one shift that conceals it. -/
theorem missing {R T : Type*} [Field R] (s : Finset T) (u : T → R)
    (h : (s.card:R) ≠ 0) (a b : R)
    (p : ∑ i ∈ s, (u i+a) = 0) (q : ∑ i ∈ s, (u i+b) = 0) : a=b := by
  simp only [sum_add_distrib,sum_const,nsmul_eq_mul] at p q
  apply mul_left_cancel₀ h
  exact add_left_cancel (p.trans q.symm)

/--
id: F3025
from: [I0443, F3022, E03119]
keywords: [activation sum, soundness, affine comparison, weighted lookup]

A false projected output fixed before a noisy activation sum can
pass the combined equality at most once. -/
theorem uniqueMask {R : Type*} [Field R] (x y u v a b : R) (ne : x ≠ y)
    (p : x+a*u=y+a*v) (q : x+b*u=y+b*v) : a=b := by
  by_cases h : u=v
  · rw [h] at p
    exact (ne (add_right_cancel p)).elim
  apply mul_right_cancel₀ (sub_ne_zero.mpr h)
  linear_combination p - q

end Akita.VirtualSwiGLU
