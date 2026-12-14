import Akita.CutForest
import Akita.ComparisonRisk

/-! I0192. All 57 residual stages share one shift. Seven zero stages
are allowed only before subtraction and with a nonzero shift. -/
namespace Akita.StageProduct
open Finset QuotientReads Polynomial
variable {F : Type*} [Field F]

def zeroTail (m : ℕ) (a : ℕ → F) (i : ℕ) := if i < m then a i else 0

/--
id: F1196
from: [I0192]
keywords: [zero padding, shifted product, range words]

Appending n zero words to m entries contributes exactly the n-th power of the common shift.
-/
theorem product (m n : ℕ) (z : F) (a : ℕ → F) :
    (∏ i ∈ range (m+n), (z-zeroTail m a i)) = (∏ i ∈ range m, (z-a i)) * z^n := by
  rw [prod_range_add]
  congr 1
  · exact prod_congr rfl fun i hi => by simp [zeroTail,mem_range.mp hi]
  · simp [zeroTail]

/--
id: F1197
from: [I0192, F1137, F1196]
keywords: [aligned cells, grand product, residual stages]

Grouping contiguous k-word stages preserves the real product times one power for each dummy word.
-/
theorem grouped (k m n : ℕ) (z : F) (a : ℕ → F) :
    (∏ i ∈ range (m+n), CutForest.cell k (fun j => z-zeroTail (k*m) a j) i) =
      (∏ i ∈ range (k*m), (z-a i)) * z^(k*n) := by
  rw [CutForest.cells,Nat.mul_add,product]

/--
id: F1198
from: [I0192, F1196]
keywords: [multiplicative cancellation, shifted product, public padding]

Dividing the padded product by its public factor at a nonzero shift recovers the real product even if a real factor vanishes.
-/
theorem unpad (m n : ℕ) (z : F) (hz : z ≠ 0) (a : ℕ → F) :
    (∏ i ∈ range (m+n), (z-zeroTail m a i)) * (z^n)⁻¹ = ∏ i ∈ range m, (z-a i) := by
  rw [product,mul_inv_cancel_right₀ (pow_ne_zero _ hz)]

/--
id: F1199
from: [I0192, F1033]
keywords: [multiplicity, degree, cancellation]

The padded comparison with the original count exponent reduces to the original polynomial equality at a nonzero shift.
-/
theorem countCheck (p t : F[X]) (z : F) (hz : z ≠ 0) (n k : ℕ)
    (ok : p.eval z * z^n * (z^n)⁻¹ * z^k = t.eval z * z^k) :
    p.eval z = t.eval z := by
  rw [mul_inv_cancel_right₀ (pow_ne_zero _ hz)] at ok
  exact ComparisonRisk.counted p t z k hz ok

/--
id: F1200
from: [I0192]
keywords: [adaptive cancellation, dummy stage, counterexample]

An unconstrained padding word chosen after the shift can offset an arbitrary changed one-word product whenever the intended divisors are nonzero.
-/
theorem missing (z a b : F) (ha : z ≠ a) (hz : z ≠ 0) (different : a ≠ b) :
    ∃ x : F, x ≠ 0 ∧ (z-a)*(z-x) = (z-b)*z := by
  refine ⟨z - (z-b)*z/(z-a), ?_, ?_⟩
  · intro h
    have h' := (eq_div_iff (sub_ne_zero.mpr ha)).mp (sub_eq_zero.mp h)
    rw [mul_comm z] at h'
    exact different (sub_right_inj.mp (mul_right_cancel₀ hz h'))
  · rw [sub_sub_cancel,mul_div_cancel₀ _ (sub_ne_zero.mpr ha)]

/--
id: F1201
from: [I0192, F0784]
keywords: [multilinear evaluation, zero padding, residual stages]

With the real stages first, a multilinear evaluation on the padded cube uses only the corresponding prefix of the original weights.
-/
theorem sparseRead (m : ℕ) (x : List F) (bound : m ≤ 2^x.length) (a : ℕ → F) :
    QuotientReads.bind x (zeroTail m a) 0 = ∑ j ∈ range m, weight x j * a j := by
  rw [dense,Nat.mul_zero]
  simp only [zero_add]
  rw [← sum_subset (range_mono bound) (f := fun j => weight x j * zeroTail m a j)
    (fun j _ hj => by simp [zeroTail,mt mem_range.mpr hj])]
  exact sum_congr rfl fun i hi => by simp [zeroTail,mem_range.mp hi]

/--
id: F1202
from: [I0192, F0784, F1140, F1201]
keywords: [shifted terminal, stage address, range projection]

Subtracting the shifted terminal once gives the sum of the real stage reads with their own coefficients at the shared point.
-/
theorem terminal (m : ℕ) (x : List F) (bound : m ≤ 2^x.length) (a : ℕ → F) (z r : F) :
    r * (z - QuotientReads.bind x (fun i => z-zeroTail m a i) 0) =
      ∑ j ∈ range m, (r * weight x j) * a j := by
  have h : QuotientReads.bind x (fun i => z-zeroTail m a i) 0 =
      z - QuotientReads.bind x (zeroTail m a) 0 := by
    rw [dense,dense]
    simp_rw [mul_sub]
    rw [sum_sub_distrib,← sum_mul,CutForest.mass,one_mul]
  rw [h,sub_sub_cancel,sparseRead m x bound,mul_sum]
  simp only [mul_assoc]

open RowCheck Fintype in
/--
id: F1203
from: [I0192, F0976]
keywords: [Schwartz-Zippel, dummy stage, fixed discrepancy]

For tables fixed before the draws, a changed dummy entry yields a discrepancy with at most n field units of evaluation error.
-/
theorem fixedDummy [DecidableEq F] {n : ℕ} (v w : Row n → F) (j : Row n)
    (dummy : w j = 0) (lie : v j ≠ 0) (S : Finset F) :
    #{r ∈ piFinset (fun _ : Fin n => S) | ∑ i, (v i - w i) * eqWeight r i = 0} /
      (#S ^ n : ℚ≥0) ≤ (n : ℚ≥0) / #S :=
  MultipleRoots.rootRisk (fun i => v i - w i) j (by simpa [dummy]) S

open Checkpoint ProductLeaves in
/--
id: F1204
from: [I0192, F1017]
keywords: [checkpoint, short words, product tree]

Two reconstructed four-word products combine to the same eight-word product as their expanded pair factors.
-/
theorem eight (z : F) (a b c d : F × F) :
    (pair z a * pair z b) * (pair z c * pair z d) =
      (ProductLeaves.prod z a * ProductLeaves.prod z b) *
      (ProductLeaves.prod z c * ProductLeaves.prod z d) := by
  rw [upward,upward]

/--
id: F1205
from: [I0192, F1023]
keywords: [geometric sum, memory lifetime, regeneration]

The omitted level has exactly two more elements than the stored upper levels combined.
-/
theorem stored (n : ℕ) :
    Checkpoint.slots (n+1) + 2 = 2^(n+2) ∧
    Checkpoint.slots (n+2) - Checkpoint.slots (n+1) = 2^(n+2) := by
  refine ⟨Checkpoint.layers (n+1), ?_⟩
  rw [Checkpoint.slots,sum_range_succ,← Checkpoint.slots,Nat.add_sub_cancel_left]

/--
id: F1206
from: [I0192]
keywords: [Qwen3-0.6B, residual stages, multiplicity, peak payload]

At height 1024 the real mass is below the 28-bit limit and the padded mass reaches it. The padded words and the reconstructed level occupy 1.5 GiB together.
-/
theorem capacity :
    let k := 2^22
    57*k=239075328 ∧ 7*k=29360128 ∧ 57*k < 2^28 ∧
    57*k+7*k=2^28 ∧ 64*k*2=536870912 ∧
    (2^26-2)*16=1073741792 ∧ 2^26*16=1073741824 ∧
    2^26*16+64*k*2=1610612736 := by decide

def previous (b : ℕ) :=
  3 * PackedForest.fields 1 (b+6) + PackedForest.fields 1 (b+5) + PackedForest.fields 1 (b+2)

/--
id: F1207
from: [I0192]
keywords: [communication, GKR, residual stages]

One product in place of five saves 26,384, 31,824 or 37,776 bytes of scalar messages at the three supported heights.
-/
theorem costs :
    previous 20 = 3147 ∧ PackedForest.fields 1 28 = 786 ∧
    (previous 16 - PackedForest.fields 1 24)*16 = 26384 ∧
    (previous 18 - PackedForest.fields 1 26)*16 = 31824 ∧
    (previous 20 - PackedForest.fields 1 28)*16 = 37776 := by decide

end Akita.StageProduct
