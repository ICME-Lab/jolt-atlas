import Akita.DirectGaps

/-! I0328. Attach three live gap claims to one late histogram.
The product-tree and parent reductions are separate. -/
namespace Akita.GapReads
open Finset DirectGaps GatedLabels AffineLookup
noncomputable section
variable {I J F : Type*} [Field F] {p : ℕ}

def slopes (row : J → I) (d : J → ℕ) (u : I → F) : Option Bool → J → F
  | none, _ => 1
  | some false, j => if d j=0 then 0 else 1
  | some true, j => u (row j)

/--
id: F2315
from: [I0328, E02545]
keywords: [sparse shift, terminal expression, row read, affine projection]

The two occurrence endpoints only add linear row reads, an explicit
constant and the public offset and support maps to score and value reads.
-/
theorem terminal (m s d w t u a b c A B : F) :
    A*(m-s-d)+B*(w+a+b*t+c*u) =
    (-A*s+B*w) + (A*m+B*c*u) + (B*a+B*b*t-A*d) := by ring

variable [DecidableEq F]

/--
id: F2316
from: [I0328, F2311, E02545]
keywords: [exception mask, shifted gap, affine lookup, projected read]

The first nonconstant direction of the label column gives the exact
sum of displaced labels, without requiring the support in the key.
-/
theorem shifted (s : Finset J) (k : J → F) (row : J → I) (d x : J → ℕ)
    (u : I → F) (E : F → F) (e : ℕ → ℕ) (labels : ∀ j ∈ s, E (k j)=e (x j)) :
    read s k (slopes row d u (some false)) (GatedLabels.columns 0 E true) =
      ∑ j ∈ s, if d j=0 then 0 else (e (x j):F) := by
  apply sum_congr rfl
  intro j hj
  simp [GatedLabels.columns,slopes,labels j hj]

/--
id: F2317
from: [I0328, E02545]
keywords: [attention, projected label, direct table]

The fixed affine intercept reproduces the application dot product.
-/
theorem projected (s : Finset J) (k w : J → F) (x : J → ℕ)
    (E : F → F) (e : ℕ → ℕ) (labels : ∀ j ∈ s, E (k j)=e (x j)) :
    read s k w (GatedLabels.columns 0 E true) =
      ∑ j ∈ s, w j * (e (x j):F) := by
  apply sum_congr rfl
  intro j hj
  simp [GatedLabels.columns,labels j hj,mul_comm]

variable [DecidableEq I]

/--
id: F2318
from: [I0328, F2312, E02542, E02545]
keywords: [row product, terminal read, virtual multiplicity, zero test]

The second nonconstant direction on the indicator is precisely
the row-product endpoint, for arbitrary fixed endpoint coefficients.
-/
theorem counts (r : Finset I) (s : Finset J) (k : J → F) (row : J → I)
    (d x : J → ℕ) (u : I → F) (E : F → F)
    (active : ∀ j ∈ s, row j ∈ r) (same : ∀ j ∈ s, k j=0 ↔ x j=0) :
    read s k (slopes row d u (some true)) (GatedLabels.columns 0 E false) =
      ∑ i ∈ r, u i * (zeros s row x i:F) := by
  have each : ∀ i, (zeros s row x i:F) =
      ∑ j ∈ s, if row j=i ∧ x j=0 then (1:F) else 0 := by
    intro i
    exact (sum_boole _ _).symm
  simp_rw [each,Finset.mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j hj
  rw [sum_eq_single_of_mem (row j) (active j hj)]
  · simp [GatedLabels.columns,slopes,same j hj]
  · intro i _ ne
    simp [Ne.symm ne]

def exactReads (s : Finset J) (r : Finset I) (D : Finset F) (row : J → I)
    (k w : J → F) (d x : J → ℕ) (u : I → F) (e : ℕ → ℕ) (out endpt : F) : Prop :=
  (∀ j ∈ s, k j ∈ D) ∧
  (∑ j ∈ s, if d j=0 then 0 else (e (x j):F)) = 0 ∧
  out = ∑ j ∈ s, w j * (e (x j):F) ∧
  endpt = ∑ i ∈ r, u i * (zeros s row x i:F)

/--
id: F2319
from: [I0328, F1967, F2316, F2317, F2318, E02545]
keywords: [direct gap, two poles, affine histogram, row product, soundness]

For a fixed prefix the same one affine and two reciprocal challenges
cover all three claims and alphabet membership. The table may depend
on all three affine coefficients, but not on either pole.
-/
theorem risk [CharP F p] [Fintype F] (s : Finset J) (r : Finset I) (D : Finset F)
    (row : J → I) (k w : J → F) (d x : J → ℕ) (u : I → F)
    (E : F → F) (e : ℕ → ℕ) (endpt : F) (small : s.card < p)
    (active : ∀ j ∈ s, row j ∈ r)
    (decode : ∀ j ∈ s, k j ∈ D → E (k j)=e (x j) ∧ (k j=0 ↔ x j=0))
    (v : Bool → F) (m : Bool → Option Bool → F)
    (mask : m true (some false)=0) (root : m false (some true)=endpt)
    (bad : ¬exactReads s r D row k w d x u e (v true) endpt)
    (c : (Option Bool → F) → F → F)
    (a : Finset ((Option Bool → F) × F × F))
    (table : ∀ z ∈ a, ∀ l, DirectBins.fold z.1 (v l) (m l) =
      DirectBins.dot D (c z.1) (GatedLabels.columns 0 E l))
    (poles : ∀ z ∈ a,
       ColumnLookup.passes s k (DirectBins.column w z.1 (slopes row d u)) D (c z.1) z.2.1 ∧
       ColumnLookup.passes s k (DirectBins.column w z.1 (slopes row d u)) D (c z.1) z.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  refine AffineLookup.risk s D k w (slopes row d u) none (by intros; rfl)
    small (GatedLabels.columns 0 E) v m ?_ c a table poles
  by_contra! h
  have labels := fun j hj => (decode j hj (h.1 j hj)).1
  have same := fun j hj => (decode j hj (h.1 j hj)).2
  exact bad ⟨h.1,
    (shifted _ _ _ _ _ _ _ _ labels).symm.trans (((h.2 true).2 (some false)).symm.trans mask),
    (h.2 true).1.trans (projected _ _ _ _ _ _ labels),
    root.symm.trans (((h.2 false).2 (some true)).trans (counts _ _ _ _ _ _ _ _ active same))⟩

end
end Akita.GapReads
