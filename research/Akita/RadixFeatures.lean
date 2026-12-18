import Akita.OctalAddress

/-! I0701. The shift and the low projection are two linear
forms of exactly the same digit functions. -/
namespace Akita.RadixFeatures
open Finset RadixFold RadixExchange OctalAddress
open StripBits (step)
open RadixUpper (chunks)

def digitAt (j k : ℕ) (x : ℤ) := x/((2:ℤ)^j)^k%2^j
def digits (j n : ℕ) (x : ℤ) :=
  ∑ k ∈ range n, ((2:ℤ)^j)^k*digitAt j k x
def shift (b v : ℤ) (i j n : ℕ) (x : ℤ) :=
  ∑ k ∈ range n, step b v (i+j*k)*digitAt j k x

/--
id: F5054
from: [I0167, I0410, I0701, F0897, F2733, F5037, E04977]
keywords: [Euclidean remainder, digit basis, active prefix, signed integer]

The fixed little-endian digit functions reconstruct every prefix.
This includes the empty prefix and arbitrary high bits.
-/
theorem project (j n : ℕ) (x : ℤ) :
    digits j n x=x%((2:ℤ)^j)^n := by
  induction n with
  | zero => simp [digits]
  | succ n ih =>
    let B : ℤ := 2^j
    have bound : 0≤B^n := by unfold B; positivity
    have last := Int.emod_add_mul_ediv (x/B^n) B
    rw [Int.ediv_ediv_of_nonneg bound] at last
    have full := Int.emod_add_mul_ediv x (B^n*B)
    have head := Int.emod_add_mul_ediv x (B^n)
    rw [digits,sum_range_succ,← digits,ih,digitAt,pow_succ]
    change x%B^n+B^n*(x/B^n%B)=x%(B^n*B)
    linear_combination B^n*last+head-full

/--
id: F5055
from: [I0167, I0697, I0701, F0897, F4941, F5034, F5035, E04977]
keywords: [digit basis, centered steps, shared prefix, displacement]

The same digits reconstruct the centered displacement at any
starting position with public coefficients.
-/
theorem translate (b v : ℤ) (i j n : ℕ) (x : ℤ) :
    move b v i (List.replicate n j) x=shift b v i j n x := by
  induction n generalizing i x with
  | zero => simp [move,shift]
  | succ n ih =>
    rw [List.replicate_succ,move,ih,shift,shift,sum_range_succ',add_comm]
    congr 1
    · refine sum_congr rfl fun k _ => ?_
      rw [digitAt,digitAt,pow_succ',Int.ediv_ediv_of_nonneg (by positivity : (0:ℤ)≤2^j)]
      rw [show i+j+j*k=i+j*(k+1) by ring]
    · simp [digitAt]

/--
id: F5056
from: [I0545, I0701, F5035, F5036, F5038, E04977]
keywords: [separate reads, mixed radices, independent words, active chunks]

For any two digit lists, only the first word contributes to
the first displacement and only the second word to the second.
-/
theorem separated (b v t u : ℤ) (xs ys : List ℕ) :
    move b v 0 (xs++ys) (joinLow (2^xs.sum) (2^ys.sum) t u) =
    move b v 0 xs t+move b v xs.sum ys u := by
  have h : (0:ℤ)<2^xs.sum := by positivity
  have clear (i : ℕ) (ds : List ℕ) (x : ℤ) :
      move b v i ds (x%2^ds.sum)=move b v i ds x := by
    have e := periodic b v i ds (x%2^ds.sum) (x/2^ds.sum)
    rw [Int.emod_add_mul_ediv] at e
    exact e.symm
  rw [RadixFold.append,joinLow,periodic,Int.add_mul_ediv_left _ _ h.ne',
    Int.ediv_eq_zero_of_lt (Int.emod_nonneg _ h.ne') (Int.emod_lt_of_pos _ h),
    Nat.zero_add,Int.zero_add,clear,clear]

/--
id: F5057
from: [I0700, I0701, F5032, F5041, F5054, F5055, F5056, E04977]
keywords: [octal returns, binary returns, simultaneous affine forms, prefix reuse]

The two binary and four octal digit families recover the two
low prefixes and the whole displacement for every supported width.
-/
theorem octal (b v t u : ℤ) (m : ℕ) :
    t%L m=digits 1 (m%3) t ∧ u%C m=digits 3 (m/3) u ∧
    move b v 0 (chunks m) (joinLow (L m) (C m) t u)=
      shift b v 0 1 (m%3) t+shift b v (m%3) 3 (m/3) u := by
  have e := separated b v t u (List.replicate (m%3) 1) (List.replicate (m/3) 3)
  have first : (List.replicate (m%3) 1).sum=m%3 := by simp
  have last : (List.replicate (m/3) 3).sum=3*(m/3) := by simp [mul_comm]
  rw [first,last,translate,translate] at e
  exact ⟨by rw [project,L,pow_one],by rw [project,C,pow_mul],e⟩

end Akita.RadixFeatures
