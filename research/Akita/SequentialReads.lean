import Akita.ColumnLookup

/-! I0759. Total tables give fixed target values even before
membership is known. The only routing hypothesis concerns the public map. -/
namespace Akita.SequentialReads
open Finset ColumnLookup Polynomial
noncomputable section

variable {I J F : Type*} [Field F]

structure Data (I J F : Type*) where
  o : J → I
  q : I → F
  k : J → F
  e : I → F
  f : I → F
  h : I → F
  τ : J → F
  A : F → F
  C : F → F
  B : F → F
  X : F → F
  Hq : F → F
  V : F → F
  Y : F → F
  Hk : F → F

variable (d : Data I J F) (s : Finset I) (u : Finset J) [DecidableEq I]

def block (i : I) := u.filter fun j => d.o j = i

def queryColumns (x : F) := ![d.A x,d.C x,d.B x,d.X x,d.Hq x]
def queryWeight (i : I) :=
  ![∑ _j ∈ block d u i, d.e i,
    ∑ _j ∈ block d u i, d.f i,
    ∑ j ∈ block d u i, d.e i * d.V (d.k j),
    ∑ j ∈ block d u i, d.h i * d.Y (d.k j),
    ∑ j ∈ block d u i, d.τ j]

def joint :=
  ∑ j ∈ u, let i := d.o j
    d.e i * (d.A (d.q i) + d.B (d.q i) * d.V (d.k j)) + d.f i * d.C (d.q i)
    + d.h i * d.X (d.q i) * d.Y (d.k j) + d.τ j * (d.Hq (d.q i) - d.Hk (d.k j))

def keyTile := ∑ j ∈ u, d.τ j * d.Hk (d.k j)

/--
id: F5633
from: [I0759, F1803]
keywords: [diagonal, shared address, chunk total, rank one, tile discrepancy]

A five-column table over physical queries checks the entire
aggregate plus one key-only correction. Empty chunks contribute
zero to the tracked coefficient.
-/
theorem query (valid : ∀ j ∈ u, d.o j ∈ s) :
    (message s d.q (queryWeight d u) (queryColumns d)).coeff 5 =
      joint d u + keyTile d u := by
  rw [target,joint,keyTile,← sum_add_distrib,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  simp only [Fin.sum_univ_succ,queryWeight,queryColumns,Matrix.cons_val_zero,
    Matrix.cons_val_succ,Finset.univ_eq_empty,Finset.sum_empty,add_zero,block,
    sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  rw [(mem_filter.mp hj).2]
  ring

variable (θ : I → F) (r : F)
def remainder :=
  ∑ j ∈ u, let i := d.o j
    θ i * (r^3 * d.e i * d.V (d.k j) + r^4 * d.h i * d.Y (d.k j))

/--
id: F5634
from: [I0759, F5633]
keywords: [query projection, weighted terminal, key remainder, repeated owner]

The query weight read leaves one key-dependent target.
All multiplicities, including zero, are allowed.
-/
theorem queryLeaf (valid : ∀ j ∈ u, d.o j ∈ s) :
    (∑ i ∈ s, θ i * weights (queryWeight d u) r i) =
      (∑ i ∈ s, θ i * (1 + ((block d u i).card : F) * (r*d.e i+r^2*d.f i))) +
      r^5 * (∑ j ∈ u, θ (d.o j) * d.τ j) + remainder d u θ r := by
  have formula (w : Fin 5 → F) :
      (left w).eval r = 1+r*w 0+r^2*w 1+r^3*w 2+r^4*w 3+r^5*w 4 := by
    simp [left, Fin.sum_univ_succ]
    ring
  have cnt (i : I) : ((block d u i).card : F) * (r*d.e i+r^2*d.f i) =
      ∑ _j ∈ block d u i, (r*d.e i+r^2*d.f i) := by rw [sum_const,nsmul_eq_mul]
  rw [remainder,mul_sum,add_assoc,← sum_add_distrib (s := u),
    ← sum_fiberwise_of_maps_to valid,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [weights,formula,cnt]
  simp only [queryWeight,Matrix.cons_val,mul_add,mul_sum,
    ← sum_add_distrib,block,add_assoc]
  congr 1
  refine sum_congr rfl fun j hj => ?_
  rw [(mem_filter.mp hj).2]
  ring

omit [DecidableEq I]
variable (η : F)
def keyColumns (x : F) := ![d.V x,d.Y x,d.Hk x]
def keyWeight (j : J) :=
  ![θ (d.o j) * r^3 * d.e (d.o j), θ (d.o j) * r^4 * d.h (d.o j), η * d.τ j]

/--
id: F5635
from: [I0759, F1803, F5634]
keywords: [second diagonal, key address, adaptive columns, rank one]

The second table consumes both remaining key-dependent targets
using only the fixed labels, the earlier query point and public data.
-/
theorem key :
    (message u d.k (keyWeight d θ r η) (keyColumns d)).coeff 3 =
      remainder d u θ r + η * keyTile d u := by
  rw [target,remainder,keyTile,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp [Fin.sum_univ_succ,keyWeight,keyColumns]
  ring

/--
id: F5636
from: [I0759, F5635]
keywords: [joint equality weight, key terminal, private label, second projection]

The last read is linear in the two label directions. The earlier
and later point factors meet at the same record.
-/
theorem keyLeaf (φ : J → F) (σ : F) :
    (∑ j ∈ u, φ j * weights (keyWeight d θ r η) σ j) =
      (∑ j ∈ u, φ j) + σ*r^3*(∑ j ∈ u, φ j * θ (d.o j) * d.e (d.o j)) +
      σ^2*r^4*(∑ j ∈ u, φ j * θ (d.o j) * d.h (d.o j)) +
      σ^3*η*(∑ j ∈ u, φ j * d.τ j) := by
  simp only [mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  simp [weights,left,Fin.sum_univ_succ,keyWeight]
  ring

/--
id: F5637
from: [I0759, F5635]
keywords: [adaptive batching, independent challenge, fixed tile claim, exceptional value]

For fixed claims a wrong pair passes the key target at most once.
This includes a right remainder and a wrong tile claim.
-/
theorem combine (P K : F) (bad : P ≠ remainder d u θ r ∨ K ≠ keyTile d u)
    (a : Finset F) (ok : ∀ t ∈ a, P + t*K =
      (message u d.k (keyWeight d θ r t) (keyColumns d)).coeff 3) :
    a.card ≤ 1 := by
  simp_rw [key] at ok
  apply card_le_one.mpr
  intro x hx y hy
  by_contra ne
  have eq : (x-y) * (K-keyTile d u) = 0 := by
    linear_combination ok x hx - ok y hy
  have k := sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_left (sub_ne_zero.mpr ne))
  exact (bad.resolve_right (not_not.mpr k)) (add_right_cancel (by simpa only [k] using ok x hx :
    P + x * keyTile d u = remainder d u θ r + x * keyTile d u))

end
end Akita.SequentialReads
