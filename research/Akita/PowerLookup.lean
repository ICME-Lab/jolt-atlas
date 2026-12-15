import Akita.GapPolynomial

/-! I0346. Enforce the two generating-function evaluations with
one guarded lookup of a decoded bounded key. -/
namespace Akita.PowerLookup
open Finset DirectBins GapPolynomial
open Suffix (bound Q sectionAt)
noncomputable section
variable {F I : Type*} [Field F]

def weight (m : I → ℕ) (r : F) (i : I) := r^(m i)

def dir (m : I → ℕ) (r : F × F) (j : Bool) (i : I) :=
  if j then weight m r.2 i else 1

def f (L : ℕ) (x : F → ℕ) (r : F × F) (l : Bool) (z : F) :=
  (if l then r.2 else r.1)^(L-x z)

/--
id: F2417
from: [I0346, F2412, E02610]
keywords: [diagonal read, power weights, guarded lookup, decoded key]

The two prescribed entries are precisely the two upper-bound
tests, even when the input is a label of another table.
-/
theorem reads (s : Finset I) (L : ℕ) (k : I → F) (m : I → ℕ)
    (x : F → ℕ) (r : F × F) :
    AffineLookup.read s k (weight m r.1) (f L x r false)=left s L m (x ∘ k) r.1 ∧
    AffineLookup.read s k (dir m r true) (f L x r true)=left s L m (x ∘ k) r.2 := by
  simp only [AffineLookup.read,dot,left,Function.comp_apply,dir,weight,f,Bool.false_eq_true,↓reduceIte]
  constructor <;> exact sum_congr rfl fun _ _ => mul_comm _ _

/--
id: F2418
from: [I0346, F2411, F2412, E02610]
keywords: [complement histogram, simultaneous powers, honest reconstruction]

For a correct population the ordinary early count vector works
for every pair of draws without a nonzero condition.
-/
theorem complete (s : Finset I) (L K : ℕ) (m x : I → ℕ) (r : F)
    (width : ∀ i ∈ s, m i≤K) (valid : ∀ i ∈ s, x i≤L ∧ x i≤m i) :
    left s L m x r=right L K (counts F s m x) r := by
  obtain ⟨a,b⟩ := evals s L K m x (counts F s m x) r
  rw [← a,← b,honest F s L K m x width valid]

/--
id: F2419
from: [I0346, F1964, F2417, E02610]
keywords: [guard direction, fixed intercept, finite field, simultaneous weights]

The first power uses the fixed intercept and the second uses
one fresh coefficient. The guard is independent of both powers.
-/
theorem single (m : I → ℕ) (r : F × F) (v : Bool → F) (i : I) :
    column (weight m r.1) v (dir m r) i =
      r.1^(m i)+v true*r.2^(m i)+v false := by
  simp only [column,DirectBins.fold,Fintype.sum_bool,dir,weight,Bool.false_eq_true,↓reduceIte]
  ring

variable [Fintype F] [DecidableEq F] {p : ℕ} [CharP F p]

/--
id: F2420
from: [I0346, F0534, F1967, F2416, F2417, E02610]
keywords: [conditional upper bound, comparison soundness, one occurrence, affine histogram, independent poles]

For exact scalar tests, a missing key or a threshold violation
passes with probability bounded by the two-power loss, the affine
loss and the two-pole loss. Neither cross entries nor late histogram
need to be independent of the earlier power draws.
-/
theorem risk (s : Finset I) (D : Finset F) (L K : ℕ)
    (k : I → F) (m : I → ℕ) (x : F → ℕ) (h : ℕ → F)
    (small : s.card<p) (width : ∀ i ∈ s, m i≤K)
    (cap : ∀ a ∈ D, x a≤L)
    (bad : ∃ i ∈ s, k i ∉ D ∨ m i<x (k i))
    (v : F × F → Bool → F) (t : F × F → Bool → Bool → F)
    (first : ∀ r, v r false=right L K h r.1)
    (second : ∀ r, t r true true=right L K h r.2)
    (c : F × F → (Bool → F) → F → F)
    (a : Finset ((F × F) × (Bool → F) × F × F))
    (table : ∀ z ∈ a, ∀ l, DirectBins.fold z.2.1 (v z.1 l) (t z.1 l) =
      dot D (c z.1 z.2.1) (f L x z.1 l))
    (poles : ∀ z ∈ a, ColumnLookup.passes s k
      (column (weight m z.1.1) z.2.1 (dir m z.1)) D (c z.1 z.2.1) z.2.2.1 ∧
      ColumnLookup.passes s k
      (column (weight m z.1.1) z.2.1 (dir m z.1)) D (c z.1 z.2.1) z.2.2.2) :
    bound (Q F*Q F) ((L+K)*(L+K)+(Q F+(s.card+D.card-1)*(s.card+D.card-1))) a := by
  classical
  let good := univ.filter fun r : F × F =>
    (∀ i ∈ s, k i∈D) ∧ left s L m (x ∘ k) r.1 = right L K h r.1 ∧
      left s L m (x ∘ k) r.2 = right L K h r.2
  refine Suffix.join a good _ _ _ ?_ ?_
  · by_cases valid : ∀ i ∈ s, k i∈D
    · obtain ⟨i,hi,b⟩ := bad
      exact GapPolynomial.risk s L K m (x ∘ k) h small width
        ⟨i,hi,b.resolve_left (not_not.mpr (valid i hi)),cap _ (valid i hi)⟩
        good fun _ hr => (mem_filter.mp hr).2.2
    · have eg : good=∅ := eq_empty_iff_forall_notMem.mpr fun _ hr => valid (mem_filter.mp hr).2.1
      simp [eg,bound]
  intro r hr
  apply AffineLookup.risk s D k (weight m r.1) (dir m r) false (by intros; rfl) small
    (f L x r) (v r) (t r) _ (c r) (sectionAt a r)
    (fun y hy => table (r,y) (mem_filter.mp hy).2)
    (fun y hy => poles (r,y) (mem_filter.mp hy).2)
  by_contra! correct
  obtain ⟨l,u⟩ := reads s L k m x r
  apply hr
  refine mem_filter.mpr ⟨mem_univ _,correct.1,?_,?_⟩
  · exact l.symm.trans ((correct.2 false).1.symm.trans (first r))
  · exact u.symm.trans (((correct.2 true).2 true).symm.trans (second r))

/--
id: F2421
from: [I0346, F2420, E02610]
keywords: [conditional error, comparison field, population cap]

An example of charging both squared errors together.
-/
theorem allowance (N M L K : ℕ) (ns : N≤2^36) (ms : M≤2^28)
    (ls : L≤2^28) (ks : K≤2^28) :
    let q : ℕ := (2^64-59)^2
    (L+K)*(L+K)+(q+(N+M-1)*(N+M-1)) ≤ 2*q := by
  have a := Nat.mul_self_le_mul_self (show L+K≤2^29 by omega)
  have b := Nat.mul_self_le_mul_self (show N+M-1≤2^37 by omega)
  dsimp
  omega

end
end Akita.PowerLookup
