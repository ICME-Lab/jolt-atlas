import Akita.RangeCost

/-! Weighted octal range messages from two finite endpoint tables. -/

namespace Akita.Moments
open Finset WordFold
variable {A I K : Type*} [Field A] [Fintype I] [Fintype K]

def center (x : A) := 2*x+1

/--
id: F0274
from: [I0102, F0166]
keywords: [range polynomial, moments, even symmetry]

Centered words turn the eight consecutive roots into four
opposite pairs. The equality holds at arbitrary extension points.
-/
theorem even (x : A) :
    let z := center x
    256 * Octal.test x = 11025 - 12916*z^2 + 1974*z^4 - 84*z^6 + z^8 := by
  unfold Octal.test center
  dsimp only
  ring

/--
id: F0275
from: [I0102, F0234]
keywords: [range polynomial, moments, affine centering]

The centering shift commutes with every challenge, including
non-Boolean interpolation samples.
-/
theorem affine (t x y : A) :
    center (mix t x y) = (1-t)*center x + t*center y := by
  unfold center mix
  ring

def moment (w x y : I → A) (j k : ℕ) := ∑ i, w i * (x i ^ j * y i ^ k)

def band (w x y : I → A) (u v : A) (n : ℕ) :=
  ∑ j ∈ range (n+1), (n.choose j : A) * u^j * v^(n-j) * moment w x y j (n-j)

/--
id: F0276
from: [I0102, F0274, F0275]
keywords: [range polynomial, moments, homogeneous sums]

Each homogeneous degree n needs only n+1 shared sums, at
any number of different interpolation samples.
-/
theorem homogeneous (w x y : I → A) (u v : A) (n : ℕ) :
    band w x y u v n = ∑ i, w i * (u*x i + v*y i)^n := by
  unfold band moment
  simp only [add_pow,mul_sum,mul_pow]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0277
from: [I0102, F0069, F0276]
keywords: [range polynomial, moments, grouped addresses]

Group by only the first address and reuse a single table of
second-address powers. The right key need not be independent.
-/
theorem grouped [DecidableEq K] (w : I → A) (key right : I → K) (word : K → A)
    (j k : ℕ) :
    moment w (word ∘ key) (word ∘ right) j k =
    ∑ a, (∑ i with key i = a, w i * word (right i)^k) * word a^j := by
  have h := Sparse.grouped key (fun i => w i * word (right i)^k) (fun a => word a^j)
  simp only [Fold.response,Function.comp_apply,smul_eq_mul] at h
  exact Eq.trans (sum_congr rfl fun _ _ => by simp only [Function.comp_apply]; ring) h

/--
id: F0278
from: [I0102, F0274, F0275, F0276]
keywords: [range polynomial, moments, sample reconstruction]

Complete reconstruction at one sample. Dividing by 256 is valid
over the chosen odd characteristic.
-/
theorem message (w x y : I → A) (t : A) :
    let b := band w (center ∘ x) (center ∘ y) (1-t) t
    256 * (∑ i, w i * Octal.test (mix t (x i) (y i))) =
      11025*b 0 - 12916*b 2 + 1974*b 4 - 84*b 6 + b 8 := by
  simp only [homogeneous,Function.comp_apply,mul_sum,←sum_add_distrib,←sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h := even (mix t (x i) (y i))
  simp only [affine] at h
  rw [mul_left_comm,h]
  ring

/--
id: F0279
from: [I0102, F0166, F0278]
keywords: [range polynomial, moments, constant word]

An eight-cell constant word may be removed before forming
moments. Being constant only on each half is not enough.
-/
theorem skip (r s t x : A) (z : Octal.test x = 0) :
    let y := mix s (mix r x x) (mix r x x)
    Octal.test (mix t y y) = 0 ∧
    Octal.test (mix 2 (0:ℚ) 3) ≠ 0 := by
  simp [mix,z]
  norm_num [Octal.test]

/--
id: F0280
from: [I0102, F0239, F0277]
keywords: [range polynomial, moments, storage cost]

One slab, two independent partitions for 20-bit record offsets.
The temporary permutation cost is counted as well as both tables.
-/
theorem storage :
    (1+3+5+7+9:ℕ)=25 ∧
    (4096*9*16:ℕ)=576*1024 ∧
    (8192*9*16:ℕ)=1152*1024 ∧
    (4*2^21:ℕ)=8*2^20 ∧
    (16*8^8/2:ℕ)=128*2^20 := by decide

end Akita.Moments
