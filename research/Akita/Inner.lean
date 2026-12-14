import Akita.HeadCover

/-! Exact lifting for each coefficient of a signed negacyclic dot product.
The two reductions are hypotheses on the arithmetic kernels. -/
namespace Akita.Inner
open Finset
variable {I : Type*}

def p : ℤ := 1073692673
def q : ℤ := 1073668097
def m : ℤ := p*q
def b : ℤ := 4294967296

def liftPair (u v : ℤ) :=
  let t := ((v-u) * 357845678) % q
  let x := u + p * t
  if 576394784491376640 < x then x - m else x

set_option exponentiation.threshold 1024
set_option maxRecDepth 4096

/--
id: F0575
from: [I0135]
keywords: [inner commitment, negacyclic convolution, NTT, roots of unity]

Concrete 2048th roots satisfy the half-power condition and both inverse tables use valid normalizers.
-/
theorem roots :
    295993548 ^ 1024 % p = p-1 ∧ 409813024 ^ 1024 % q = q-1 ∧
    295993548 * 898357112 % p = 1 ∧ 409813024 * 823179741 % q = 1 ∧
    1024 * 1072644145 % p = 1 ∧ 1024 * 1072619593 % q = 1 ∧
    p * 357845678 % q = 1 := by decide

/--
id: F0576
from: [I0135, F0575]
keywords: [inner commitment, negacyclic convolution, NTT, Chinese remainder theorem]

The centered two-residue lift is exact on its entire signed interval.
-/
theorem liftExact (z : ℤ) (bound : |z| ≤ 576394784491376640) :
    liftPair (z % p) (z % q) = z := by
  rw [abs_le] at bound
  have r : (((z % q - z % p) * 357845678) % q) = (z / p) % q := by
    have e : (z % q - z % p) * 357845678 =
        z / p + q * (357853869 * (z / p) - 357845678 * (z / q)) := by
      unfold p q
      omega
    rw [e, Int.add_mul_emod_self_left]
  unfold liftPair
  rw [r]
  have u : z % p + p * ((z / p) % q) = z - m * ((z / p) / q) := by
    unfold m p q
    omega
  dsimp only
  rw [u]
  unfold m p q
  split <;> omega

/--
id: F0577
from: [I0135]
keywords: [inner commitment, negacyclic convolution, NTT, 32-bit limbs]

Every canonical 64-bit coefficient is exactly two unsigned 32-bit limbs.
-/
theorem interval (a : ℤ) (h : 0 ≤ a) (e : a < 2^64) :
    a = a%b + b*(a/b) ∧ |a%b| ≤ b-1 ∧ |a/b| ≤ b-1 := by
  simp only [abs_le]
  unfold b
  omega

/--
id: F0578
from: [I0135, F0263]
keywords: [inner commitment, negacyclic convolution, NTT, signed product bound]

Even with arbitrary wrap signs the dot product for each limb stays below 2^56.
-/
theorem limb (s : Finset I) (n : s.card ≤ 4194304) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ b-1) (hw : ∀ i ∈ s, |w i| ≤ 4) :
    |∑ i ∈ s, a i * w i| ≤ 72057594021150720 := by
  calc
    _ ≤ ∑ i ∈ s, |a i * w i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (b-1)*4 := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (ha i hi) (hw i hi) (abs_nonneg _) (by unfold b;decide)
    _ ≤ _ := by
      rw [sum_const, nsmul_eq_mul]
      unfold b
      omega

def dot (s : Finset I) (a w : I → ℤ) := ∑ i ∈ s, a i * w i

/--
id: F0579
from: [I0135, F0576, F0578]
keywords: [inner commitment, negacyclic convolution, NTT, residue reconstruction]

The two computed residues of one limb determine its full signed negacyclic coefficient.
-/
theorem recover (s : Finset I) (n : s.card ≤ 4194304) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ b-1) (hw : ∀ i ∈ s, |w i| ≤ 4)
    (u v : ℤ) (hu : dot s a w % p = u) (hv : dot s a w % q = v) :
    liftPair u v = dot s a w := by
  rw [←hu,←hv]
  exact liftExact _ ((limb s n a w ha hw).trans (by decide))

/--
id: F0580
from: [I0135, F0577, F0579]
keywords: [inner commitment, negacyclic convolution, NTT, shared transforms]

The two shared transforms suffice if their four products give the specified dot products modulo each prime.
-/
theorem twoHalves (s : Finset I) (n : s.card ≤ 4194304) (a w : I → ℤ)
    (ha : ∀ i ∈ s, 0 ≤ a i ∧ a i < 2^64) (hw : ∀ i ∈ s, |w i| ≤ 4)
    (lo hi : I → ℤ) (hlo : ∀ i ∈ s, lo i = a i % b) (hhi : ∀ i ∈ s, hi i = a i / b)
    (u v r t : ℤ) (hu : dot s lo w % p = u) (hv : dot s lo w % q = v)
    (hr : dot s hi w % p = r) (ht : dot s hi w % q = t) :
    liftPair u v + b * liftPair r t = dot s a w := by
  have e := fun i h => interval (a i) (ha i h).1 (ha i h).2
  rw [recover s n lo w (fun i h => by rw [hlo i h];exact (e i h).2.1) hw _ _ hu hv,
      recover s n hi w (fun i h => by rw [hhi i h];exact (e i h).2.2) hw _ _ hr ht]
  unfold dot
  rw [mul_sum,←sum_add_distrib]
  refine sum_congr rfl fun i h => ?_
  rw [hlo i h, hhi i h, ← mul_assoc, ← add_mul, ← (e i h).1]

/--
id: F0581
from: [I0135, F0578]
keywords: [inner commitment, negacyclic convolution, NTT, 128-bit recombination]

Signed recombination before the final field reduction fits in 128-bit arithmetic.
-/
theorem mergedFits (lo hi : ℤ) (l : |lo| ≤ 72057594021150720)
    (h : |hi| ≤ 72057594021150720) : |lo + b * hi| < 2^89 := by
  rw [abs_le] at l h
  rw [abs_lt]
  unfold b
  omega

/--
id: F0582
from: [I0135, F0578]
keywords: [inner commitment, negacyclic convolution, NTT, unsplit counterexample]

The same worst-case estimate would fail for the unsplit matrix or a 12-bit source at this geometry.
-/
theorem needSplit :
    2 * (4194304*4*(b-1)) < m ∧ m < 2*(4194304*4*(2^64-1)) ∧
    m < 2*(4194304*2048*(b-1)) ∧
    (270*4*4096*1024:ℕ) = 4529848320 ∧ (246*4*4096*1024:ℕ)=4127195136 := by decide

end Akita.Inner
