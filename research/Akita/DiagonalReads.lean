import Akita.ZeroColumns
import Akita.TileTags

/-! I0761. Connect the tile projection to both unguarded tables.
Use a public chunk owner throughout. The data columns include
the domain masks before the tile multipliers are applied. -/
namespace Akita.DiagonalReads
open Finset ZeroColumns
noncomputable section

variable {I J F T : Type*} [Field F] {n : ℕ}

structure Data (I J F : Type*) where
  owner : J → I
  q : I → F
  k : J → F
  e : I → F
  f : I → F
  h : I → F
  A : F → F
  C : F → F
  B : F → F
  X : F → F
  L : F → F
  V : F → F
  Y : F → F

variable (d : Data I J F) (s : Finset I) (u : Finset J)

def term (j : J) :=
  let i := d.owner j
  (d.e i * d.A (d.q i) + d.f i * d.C (d.q i)) * d.L (d.k j) +
    d.e i * d.B (d.q i) * d.V (d.k j) + d.h i * d.X (d.q i) * d.Y (d.k j)

variable (l b : F → F)

def queryTable (x : F) := ![l x*d.A x,l x*d.C x,l x*d.B x,l x*d.X x]
def keyTable (x : F) := ![b x*d.L x,b x*d.V x,b x*d.Y x]

section
variable [DecidableEq I]
def chunk (i : I) := u.filter fun j => d.owner j = i
def queryPrice (i : I) :=
  ![∑ j ∈ chunk d u i, d.e i * (b (d.k j) * d.L (d.k j)),
    ∑ j ∈ chunk d u i, d.f i * (b (d.k j) * d.L (d.k j)),
    ∑ j ∈ chunk d u i, d.e i * (b (d.k j) * d.V (d.k j)),
    ∑ j ∈ chunk d u i, d.h i * (b (d.k j) * d.Y (d.k j))]

/--
id: F5653
from: [I0761, F5633, F5649]
keywords: [tile factor, query table, repeated record, zero extension]

Four columns recover the sum with separate tile multipliers even
on repeated, off-tile and unknown addresses.
-/
theorem query (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (msg s d.q (queryPrice d u b) (queryTable d l)).coeff 3 =
      ∑ j ∈ u, term d j * l (d.q (d.owner j)) * b (d.k j) := by
  rw [(target ..).1,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  simp only [Fin.sum_univ_succ,queryPrice,queryTable,Matrix.cons_val_zero,
    Matrix.cons_val_succ,Finset.univ_eq_empty,Finset.sum_empty,add_zero,chunk,
    sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  simp only [term,(mem_filter.mp hj).2]
  ring

/--
id: F5654
from: [I0761, F5647, F5653]
keywords: [tile mismatch, query coefficient, diagonal total, conditional risk]

A wrong same-tile total matches the true query coefficient on
only the exceptional fraction from the tag test.
-/
theorem projected [DecidableEq T] [DecidableEq F]
    (valid : ∀ j ∈ u, d.owner j ∈ s) (m : Fin n → ℕ) (a : T → Fin n → ℕ)
    (small : ∀ k i, a k i ≤ m i) (inj : Function.Injective a) (z : ℕ)
    (spread : ∀ k k', (∑ i, a k i) ≤ (∑ i, a k' i) + z)
    (g h : F → T) (t : F)
    (bad : (∑ j ∈ u, if g (d.q (d.owner j)) = h (d.k j) then term d j else 0) ≠ t)
    (S : Finset F) :
    #{x ∈ Fintype.piFinset (fun _ : Fin n => S) |
      (msg s d.q
        (queryPrice d u (fun k => TileTags.value x (fun i => m i - a (h k) i)))
        (queryTable d (fun q => TileTags.value x (a (g q))))).coeff 3 =
      t * TileTags.value x m} / (#S^n : ℚ≥0) ≤ (((∑ i, m i)+z : ℕ) : ℚ≥0) / #S := by
  have H := TileTags.risk m a u (fun j => g (d.q (d.owner j))) (fun j => h (d.k j))
    (term d) t small inj z spread bad S
  simpa only [TileTags.check,sub_eq_zero,query d s u _ _ valid] using H

end

variable (θ : I → F) (r : F)
def keyPrice (j : J) :=
  let i := d.owner j
  ![θ i * (d.e i + r*d.f i), θ i * r^2 * d.e i, θ i * r^3 * d.h i]

/--
id: F5655
from: [I0761, F5634, F5635, F5649, F5653]
keywords: [key coefficient, sequential table, terminal transfer, no correction]

The entire query weight claim is the middle coefficient of the
three-column key message. There is no independent key correction.
-/
theorem transfer [DecidableEq I] (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (∑ i ∈ s, θ i * price (queryPrice d u b) r i) =
      (msg u d.k (keyPrice d θ r) (keyTable d b)).coeff 2 := by
  have eval (w : Fin 4 → F) :
      (first w).eval r = w 0+r*w 1+r^2*w 2+r^3*w 3 := by
    simp [first,Fin.sum_univ_succ]
    ring
  rw [(target ..).1,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  rw [price,eval]
  simp only [queryPrice,Matrix.cons_val,mul_sum,← sum_add_distrib,chunk]
  refine sum_congr rfl fun j hj => ?_
  simp [keyPrice,keyTable,Fin.sum_univ_succ,(mem_filter.mp hj).2]
  ring

/--
id: F5656
from: [I0761, F5636, F5640, F5655]
keywords: [one label projection, joint point, private cut, zero unit]

Only a single linear combination of label vectors remains at
the second terminal for each pair of endpoint points.
-/
theorem leaf (φ : J → F) (σ : F) :
    (∑ j ∈ u, φ j * price (keyPrice d θ r) σ j) =
      ∑ j ∈ u, let i := d.owner j
        φ j * θ i * ((1+σ*r^2)*d.e i + r*d.f i + σ^2*r^3*d.h i) := by
  refine sum_congr rfl fun j _ => ?_
  simp [price,keyPrice,first,Fin.sum_univ_succ]
  ring

end
end Akita.DiagonalReads
