import Akita.ZeroColumns
import Akita.TileTags

/-! I0771. A rectangular matrix per record generalizes the sparse
read reductions to unequal and independent numbers of columns.
The public map groups any number of keys under each query. -/
namespace Akita.AxisTransfer
open Finset ZeroColumns
noncomputable section
variable {I J F T : Type*} [Field F] {m n : ℕ}

structure Data (I J F : Type*) (m n : ℕ) where
  owner : J → I
  q : I → F
  k : J → F
  A : F → Fin (m+1) → F
  B : F → Fin (n+1) → F
  H : J → Fin (m+1) → Fin (n+1) → F

variable (d : Data I J F m n) (s : Finset I) (u : Finset J)
def term (j : J) :=
  ∑ l, ∑ v, d.A (d.q (d.owner j)) l * d.H j l v * d.B (d.k j) v
variable (a b : F → F)
def queryTable (x : F) (l : Fin (m+1)) := a x * d.A x l
def keyTable (x : F) (v : Fin (n+1)) := b x * d.B x v

section
variable [DecidableEq I]
def queryPrice (i : I) (l : Fin (m+1)) :=
  ∑ j ∈ u with d.owner j=i, ∑ v, d.H j l v * (b (d.k j) * d.B (d.k j) v)

/--
id: F5746
from: [I0771, F5649, F5653, F5663, F5743, F5744]
keywords: [rectangular matrix, bilinear query, weighted lookup, chunk owner]

The middle coefficient on the first axis aggregates every
matrix entry with exactly one copy of each address tag.
-/
theorem query (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (msg s d.q (queryPrice d u b) (queryTable d a)).coeff m =
      ∑ j ∈ u, term d j * a (d.q (d.owner j)) * b (d.k j) := by
  rw [(target ..).1,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  simp only [queryPrice,queryTable,term,sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j hj => sum_congr rfl fun l _ => sum_congr rfl fun v _ => ?_
  rw [(mem_filter.mp hj).2]
  ring

/--
id: F5747
from: [I0771, F5647, F5654, F5746, E05449]
keywords: [complementary exponents, type mismatch, per-head tags, projection]

Tags may encode both the head and the record type. The risk
uses the spread of tag weights and the common exponent total.
-/
theorem projected [DecidableEq T] [DecidableEq F] {k : ℕ}
    (valid : ∀ j ∈ u, d.owner j ∈ s) (p : Fin k → ℕ) (c : T → Fin k → ℕ)
    (small : ∀ t i, c t i ≤ p i) (inj : Function.Injective c) (z : ℕ)
    (spread : ∀ t t', (∑ i, c t i) ≤ (∑ i, c t' i) + z)
    (g h : F → T) (t : F)
    (bad : (∑ j ∈ u, if g (d.q (d.owner j)) = h (d.k j) then term d j else 0) ≠ t)
    (S : Finset F) :
    #{x ∈ Fintype.piFinset (fun _ : Fin k => S) |
      (msg s d.q
        (queryPrice d u (fun y => TileTags.value x (fun i => p i - c (h y) i)))
        (queryTable d (fun y => TileTags.value x (c (g y))))).coeff m =
      t * TileTags.value x p} / (#S^k : ℚ≥0) ≤ (((∑ i, p i)+z : ℕ) : ℚ≥0) / #S := by
  have H := TileTags.risk p c u (fun j => g (d.q (d.owner j))) (fun j => h (d.k j))
    (term d) t small inj z spread bad S
  simpa only [TileTags.check,sub_eq_zero,query d s u _ _ valid] using H
end

variable (θ : I → F) (r : F)
def keyPrice (j : J) (v : Fin (n+1)) :=
  θ (d.owner j) * ∑ l, r^l.val * d.H j l v

/--
id: F5748
from: [I0771, F5649, F5655, F5664, F5746]
keywords: [bilinear lookup, transpose, second axis, rectangular matrix]

Every evaluation of a linear combination of the first price
polynomials is the middle coefficient on the second axis.
-/
theorem transfer [DecidableEq I] (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (∑ i ∈ s, θ i * price (queryPrice d u b) r i) =
      (msg u d.k (keyPrice d θ r) (keyTable d b)).coeff n := by
  rw [(target ..).1,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  simp only [price,first,Polynomial.eval_finset_sum,Polynomial.eval_monomial,
    queryPrice,keyPrice,keyTable,sum_mul,mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  rw [sum_comm]
  refine sum_congr rfl fun v _ => sum_congr rfl fun l _ => ?_
  rw [(mem_filter.mp hj).2]
  ring

/--
id: F5749
from: [I0771, F5656, F5665, F5748]
keywords: [bivariate price, terminal coefficient, two axes, matrix evaluation]

The final weight is a single bivariate evaluation of each
record's coefficient matrix multiplied by its owner weight.
-/
theorem leaf (j : J) (σ : F) :
    price (keyPrice d θ r) σ j =
    θ (d.owner j) * ∑ v, ∑ l, r^l.val * σ^v.val * d.H j l v := by
  simp only [price,first,Polynomial.eval_finset_sum,Polynomial.eval_monomial,
    keyPrice,sum_mul,mul_sum]
  refine sum_congr rfl fun v _ => sum_congr rfl fun l _ => ?_
  ring

/--
id: F5750
from: [I0771, F5743, F5749, E05449]
keywords: [two columns, common scalar, final price, disjoint types]

A scaled identity on two columns leaves the same terminal
factor for both address types. It need never be inverted.
-/
theorem two (w : Data I J F 1 1) (j : J) (c σ : F)
    (eq : ∀ l v, w.H j l v = if l=v then c else 0) :
    price (keyPrice w θ r) σ j = θ (w.owner j) * c * (1+r*σ) := by
  rw [leaf]
  simp [eq,Fin.sum_univ_succ]
  ring

/--
id: F5751
from: [I0771, F5744, F5749, E05447]
keywords: [joined label, diagonal matrix, three columns, final price]

In a joined record the third weight may be a different
combination of the same two labels.
-/
theorem three (w : Data I J F 2 2) (j : J) (c z σ : F)
    (eq : ∀ l v, w.H j l v = if l=v then (if l.val=2 then z else c) else 0) :
    price (keyPrice w θ r) σ j =
      θ (w.owner j) * (c * (1+r*σ) + z * (r*σ)^2) := by
  rw [leaf]
  simp [eq,Fin.sum_univ_succ]
  ring
  simp

end
end Akita.AxisTransfer
