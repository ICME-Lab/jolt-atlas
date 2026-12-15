import Akita.Tagged
import Akita.MultipleRoots

/-! I0211. Each tag has its own fixed error vector. A scalar claim uses
a constant vector. Zero padding at one unused tag separates an external
constant, even when every entry of another vector is the same. -/
namespace Akita.CounterMixer
open MvPolynomial Finset Fintype
noncomputable section
variable {F : Type*} [Field F] {k m n : ℕ}
abbrev Digit (k : ℕ) := Option (Fin k)
abbrev Address (k n : ℕ) := Fin n → Digit k
abbrev Axis (m n : ℕ) := Fin m ⊕ Fin n

def weight {R : Type*} [CommRing R] (x : Fin k → R) : Digit k → R
  | none => 1 - ∑ i, x i
  | some i => x i

def tensor {R : Type*} [CommRing R] (x : Fin n → Fin k → R) (a : Address k n) :=
  ∏ i, weight (x i) (a i)

def corner (a : Address k n) (i : Fin n) (j : Fin k) : F :=
  if a i = some j then 1 else 0

/--
id: F1444
from: [I0211, F0114]
keywords: [barycentric coordinates, partition of unity]

The default weight and all sampled weights sum to one.
-/
theorem mass (x : Fin k → F) : ∑ a, weight x a = 1 := by
  rw [Fintype.sum_option]
  simp [weight]

/--
id: F1445
from: [I0211, F1444]
keywords: [constant row, scalar tag, tensor product]

A constant row vector reproduces its scalar for every row draw.
-/
theorem constant (x : Fin n → Fin k → F) (d : F) :
    ∑ a, tensor x a * d = d := by
  rw [← sum_mul]
  have h : ∑ a, tensor x a = 1 := by
    unfold tensor
    rw [← Fintype.prod_sum (κ := fun _ => Digit k) (fun i => weight (x i))]
    exact prod_eq_one fun i _ => mass (x i)
  rw [h, one_mul]

/--
id: F1446
from: [I0211, F0173]
keywords: [tensor product, corner selection, tag isolation]

One choice of the independent coordinates selects exactly the requested address, including default digits.
-/
theorem isolate (a b : Address k n) :
    tensor (corner (F := F) a) b = if b = a then 1 else 0 := by
  have h (i : Fin n) : weight (corner (F := F) a i) (b i) =
      if b i = a i then 1 else 0 := by
    cases ha : a i <;> cases hb : b i <;> simp [weight, corner, ha, eq_comm]
  unfold tensor
  simp_rw [h]
  by_cases e : b = a
  · simp [e]
  obtain ⟨i, ne⟩ := Function.ne_iff.mp e
  rw [if_neg e]
  exact prod_eq_zero (mem_univ i) (if_neg ne)

def mix (d : F) (e : Address k m → Address k n → F) :
    MvPolynomial (Axis m n × Fin k) F :=
  C d + ∑ a, tensor (fun i j => X (Sum.inl i, j)) a *
    ∑ b, tensor (fun i j => X (Sum.inr i, j)) b * C (e a b)

/--
id: F1447
from: [I0211, F0115]
keywords: [polynomial evaluation, public row mask]

Evaluation of the symbolic tensor gives the product of the sampled factors.
-/
theorem readTensor {ι : Type*} (x : ι → F) (f : Fin n → Fin k → ι) (a : Address k n) :
    eval x (tensor (fun i j => X (f i j)) a) = tensor (fun i j => x (f i j)) a := by
  simp only [tensor, map_prod]
  exact prod_congr rfl fun i _ => by cases a i <;> simp [weight]

/--
id: F1448
from: [I0211, F1447]
keywords: [mixed residual, tagged sumcheck, row mask]

The full polynomial evaluates to the actual two-axis contraction with an additive constant.
-/
theorem evaluate (d : F) (e : Address k m → Address k n → F) (x : Axis m n × Fin k → F) :
    eval x (mix d e) = d + ∑ a, tensor (fun i j => x (Sum.inl i, j)) a *
      ∑ b, tensor (fun i j => x (Sum.inr i, j)) b * e a b := by
  simp only [mix, map_add, map_sum, map_mul, eval_C]
  simp_rw [readTensor x (fun i j => (Sum.inl i, j)), readTensor x (fun i j => (Sum.inr i, j))]

/--
id: F1449
from: [I0211, F1446, F1448]
keywords: [corner selection, tensor contraction]

One simultaneous tag and row selection recovers the indicated error plus the constant.
-/
theorem select (d : F) (e : Address k m → Address k n → F)
    (a : Address k m) (b : Address k n) :
    eval (fun ij => Sum.elim (corner a) (corner b) ij.1 ij.2) (mix d e) = d + e a b := by
  rw [evaluate]
  simp [isolate]

/--
id: F1450
from: [I0211, F0114, F1449]
keywords: [unused tag, separation, cancellation]

The spare tag isolates the external constant. With that constant fixed, any remaining discrepancy has a separating corner.
-/
theorem separate (d : F) (e : Address k m → Address k n → F)
    (free : ∃ a, ∀ b, e a b = 0) (bad : d ≠ 0 ∨ ∃ a b, e a b ≠ 0) : mix d e ≠ 0 := by
  obtain ⟨a, ha⟩ := free
  intro h
  have hd := select d e a (fun _ => none)
  simp [h, ha] at hd
  rcases bad with he|⟨u,v,he⟩
  · exact he hd.symm
  have hv := select d e u v
  rw [h, map_zero, ← hd, zero_add] at hv
  exact he hv.symm

/--
id: F1451
from: [I0211, F0174]
keywords: [total degree, barycentric coordinates]

Each digit costs at most one degree regardless of its alphabet size.
-/
theorem tensorDegree {ι : Type*} (f : Fin n → Fin k → ι) (a : Address k n) :
    (tensor (fun i j => (X (f i j) : MvPolynomial ι F)) a).totalDegree ≤ n := by
  unfold tensor
  refine (totalDegree_finset_prod _ _).trans ?_
  refine (sum_le_sum (g := fun _ => 1) ?_).trans (by simp)
  intro i _
  cases a i with
  | some j => simp [weight]
  | none =>
    rw [weight]
    refine (totalDegree_sub _ _).trans (max_le (by simp) ?_)
    exact (totalDegree_finset_sum _ _).trans (Finset.sup_le fun j _ => by simp)

/--
id: F1452
from: [I0211, F1451]
keywords: [degree bound, grouped counters]

Total degree is bounded by the number of tag and row axes combined.
-/
theorem cap (d : F) (e : Address k m → Address k n → F) :
    (mix d e).totalDegree ≤ m+n := by
  unfold mix
  refine (totalDegree_add _ _).trans (max_le (by simp) ?_)
  refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun a _ => ?_)
  refine (totalDegree_mul _ _).trans (Nat.add_le_add (tensorDegree _ a) ?_)
  refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun b _ => ?_)
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, add_zero]
  exact tensorDegree _ b

def layout : Axis m n × Fin k ≃ Fin ((m+n)*k) :=
  (Equiv.prodCongr finSumFinEquiv (Equiv.refl _)).trans finProdFinEquiv

/--
id: F1453
from: [I0211, F0175, F1450, F1452]
keywords: [Schwartz–Zippel, fixed discrepancy, independent draws]

Under a fresh uniform draw the fraction of vanishing tests is at most the sum of the two axis counts divided by the draw alphabet size.
-/
theorem risk [DecidableEq F] (d : F) (e : Address k m → Address k n → F)
    (free : ∃ a, ∀ b, e a b = 0) (bad : d ≠ 0 ∨ ∃ a b, e a b ≠ 0) (S : Finset F) :
    #{x ∈ piFinset (fun _ : Fin ((m+n)*k) => S) | eval (x ∘ layout) (mix d e) = 0} /
      (#S ^ ((m+n)*k) : ℚ≥0) ≤ ((m+n:ℕ) : ℚ≥0) / #S := by
  have ne : rename layout (mix d e) ≠ 0 :=
    (rename_eq_zero_iff_of_injective _ layout.injective).not.mpr (separate d e free bad)
  have h := schwartz_zippel_totalDegree ne S
  simp only [eval_rename] at h
  exact h.trans (div_le_div_of_nonneg_right
    (Nat.cast_le.mpr ((totalDegree_rename_le _ _).trans (cap d e))) (by positivity))

variable {I : Type*} [Fintype I]

def pack (tag : I → Address k m) (v : I → Address k n → F) (a : Address k m) (b : Address k n) :=
  ∑ i, if tag i = a then v i b else 0

/--
id: F1454
from: [I0211, F0986]
keywords: [sparse tags, linear combination, terminal read]

Summing only the live claims reproduces the contraction on the padded address space.
-/
theorem packed (tag : I → Address k m) (v : I → Address k n → F)
    (t : Fin m → Fin k → F) (x : Fin n → Fin k → F) :
    (∑ a, tensor t a * ∑ b, tensor x b * pack tag v a b) =
      ∑ i, tensor t (tag i) * ∑ b, tensor x b * v i b := by
  classical
  unfold pack
  simp_rw [mul_sum]
  rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun i _ => by simp

/--
id: F1455
from: [I0211, F1453, F1454]
keywords: [fixed error, injective tagging, tensor fingerprint]

Arbitrary distinct live tags with a spare suffice for the degree bound. A scalar discrepancy can use a constant row by F1445.
-/
theorem packedRisk [DecidableEq F] (tag : I ↪ Address k m)
    (spare : ∃ a, ∀ i, tag i ≠ a) (d : F) (v : I → Address k n → F)
    (bad : d ≠ 0 ∨ ∃ i b, v i b ≠ 0) (S : Finset F) :
    #{x ∈ piFinset (fun _ : Fin ((m+n)*k) => S) |
        eval (x ∘ layout) (mix d (pack tag v)) = 0} /
      (#S ^ ((m+n)*k) : ℚ≥0) ≤ ((m+n:ℕ) : ℚ≥0) / #S := by
  classical
  apply risk
  · obtain ⟨a, h⟩ := spare
    exact ⟨a, fun b => by simp [pack, h]⟩
  rcases bad with he|⟨i,b,he⟩
  · exact Or.inl he
  exact Or.inr ⟨tag i, b, by simpa [pack, tag.injective.eq_iff] using he⟩

/--
id: F1456
from: [I0211, F0894]
keywords: [binary interpolation, terminal weights]

Folding the low bit before the high bit computes the four-term multilinear extension in the original address order.
-/
theorem binaryPair (a b c d u v : F) :
    (a + u*(b-a)) + v*((c+u*(d-c))-(a+u*(b-a))) =
      (1-u)*(1-v)*a + u*(1-v)*b + (1-u)*v*c + u*v*d := by ring

/--
id: F1457
from: [I0211, F1431, F1455]
keywords: [Q10, counter bitness, work thresholds]

At twenty panels five tag axes and eight row axes suffice. The bound at local target 124 needs no work word where the arity estimate would use six work bits.
-/
theorem costs :
    20 * 32 + 20 + 2 + 1 ≤ 4^5 ∧ 4^8 = 65536 ∧
    (5+8)*3 = 39 ∧ (13:ℕ) * 2^124 ≤ (2^64-59)^2 ∧
    20*51*2^124 > (2^64-59)^2*2^5 ∧ 20*51*2^124 ≤ (2^64-59)^2*2^6 := by decide

end
end Akita.CounterMixer
