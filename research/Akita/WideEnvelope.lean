import Akita.CommonMass

/-! I0439. Which accumulators actually need a second field? -/
namespace Akita.WideEnvelope
open Finset
variable {C : Type*}

def cap : ℤ := 2^63-2^48
def radix : ℤ := 2^22

/--
id: F2991
from: [I0439, I0435, F0058, F2963, F2964, E03064]
keywords: [forty bits, common mass, signed lift, public envelope]

Q28 plus Q12 works up to the larger accumulator limit. The
bounded candidate still fits the same modular uniqueness interval.
-/
theorem widen (x y r : ℤ) (hx : |x| ≤ cap) (hy : |y| ≤ 2^22)
    (hr : 0 ≤ r ∧ r < 2^40)
    (eq : (x : ZMod RoundTie.P) = ((2^40*y+r-2^39 : ℤ) : ZMod RoundTie.P)) :
    y = (x+2^39)/2^40 ∧ r = (x+2^39)%2^40 := by
  have h := Parity.no_wrap hx
    (by rw [abs_le] at hy ⊢; unfold cap; omega) (by decide) eq
  omega

/--
id: F2992
from: [I0439, E03064]
keywords: [dyadic split, signed matrix product, arithmetic shift, limb size]

A signed value satisfying the observed-width gate has two legal
signed 32-bit parts under floor division.
-/
theorem parts (x : ℤ) (hx : |x| ≤ 2^52) :
    |x/radix| ≤ 2^30 ∧ 0 ≤ x%radix ∧ x%radix < radix ∧
    x=radix*(x/radix)+x%radix := by
  rw [abs_le] at hx
  unfold radix
  rw [abs_le]
  omega

/--
id: F2993
from: [I0439, F2992, E03064]
keywords: [limb reconstruction, integer matrix product, signed partial sum]

Recombination of the two integer dot products is exact on any subset.
-/
theorem exactSplit (s : Finset C) (w x : C → ℤ) :
    (∑ i ∈ s, w i*x i) = radix*(∑ i ∈ s, w i*(x i/radix)) + ∑ i ∈ s, w i*(x i%radix) := by
  rw [mul_sum,← sum_add_distrib]
  refine sum_congr rfl (fun i _ => ?_)
  rw [mul_left_comm radix, ← mul_add,add_comm (radix * _),Int.emod_add_mul_ediv]

variable [Fintype C]

/--
id: F2994
from: [I0439, F2992, F2993, E03064]
keywords: [signed accumulator, guard bits, absolute row norm, split product, recombination]

Check every partial sum through nonnegative majorants. A small
final integer alone would not bound signed cancellations.
-/
theorem partials (s : Finset C) (w x : C → ℤ)
    (norm : ∑ i, |w i| ≤ 2^25) (env : ∑ i, |w i| * |x i| ≤ cap) :
    let a := radix*(∑ i ∈ s, w i*(x i/radix))
    let b := ∑ i ∈ s, w i*(x i%radix)
    |b| ≤ 2^47 ∧ |a| < 2^63 ∧ |a+b| ≤ cap ∧ |a+b+2^39| < 2^63 := by
  have hi : |∑ i ∈ s, w i*x i| ≤ cap := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    simp only [abs_mul]
    exact (sum_le_sum_of_subset_of_nonneg (subset_univ s)
      (fun i _ _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))).trans env
  have lo : |∑ i ∈ s, w i*(x i%radix)| ≤ 2^47 := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ i ∈ s, |w i| * radix := by
        apply sum_le_sum
        intro i _
        rw [abs_mul]
        apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
        unfold radix
        rw [abs_le]
        omega
      _ ≤ (2^25:ℤ)*radix := by
        rw [← sum_mul]
        exact mul_le_mul_of_nonneg_right
          ((sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun i _ _ => abs_nonneg _)).trans norm)
          (by decide)
      _ = _ := by decide
  rw [exactSplit] at hi
  dsimp only
  refine ⟨lo,?_,hi,?_⟩
  · rw [abs_le] at lo hi
    rw [abs_lt]
    unfold cap at hi
    omega
  · rw [abs_le] at hi
    rw [abs_lt]
    unfold cap at hi
    omega

/--
id: F2995
from: [I0439, F2963, F2994]
keywords: [peak envelope, public value bounds, positive weights, common mass]

Each channel may use different nonnegative weights with the same row sum.
The public envelope controls the absolute product sum used by F2994.
-/
theorem envelope {J : Type*} [Fintype J] (w m : C → ℤ) (p v : C → J → ℤ)
    (pos : ∀ i j, 0 ≤ p i j) (mass : ∀ i, ∑ j, p i j = 2^28)
    (peak : ∀ i j, |v i j| ≤ m i)
    (bound : 2^28*(∑ i, |w i| * m i) ≤ cap) :
    ∑ i, |w i| * |∑ j, p i j*v i j| ≤ cap := by
  refine le_trans ?_ bound
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  rw [mul_left_comm (2^28:ℤ)]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [← mass i,sum_mul]
  apply sum_le_sum
  intro j _
  rw [abs_mul,abs_of_nonneg (pos i j)]
  exact mul_le_mul_of_nonneg_left (peak i j) (pos i j)

end Akita.WideEnvelope
