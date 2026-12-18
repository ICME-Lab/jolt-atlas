import Akita.ZeroColumns

/-! I0762. Split the dense tag between the two query columns.
The forward and reversed heads can use different projection slopes. -/
namespace Akita.PairedScatter
open Finset ZeroColumns
noncomputable section

variable {I J F : Type*} [Field F]

structure Data (I J F : Type*) where
  owner : J → I
  q : I → F
  k : J → F
  e : I → F
  f : I → F
  A : F → F
  C : F → F
  B : F → F
  Xe : F → F
  Xf : F → F
  L : F → F
  V : F → F
  Y : F → F

variable (d : Data I J F) (s : Finset I) (u : Finset J)

def term (j : J) :=
  let i := d.owner j
  (d.e i * d.A (d.q i) + d.f i * d.C (d.q i)) * d.L (d.k j) +
    d.e i * d.B (d.q i) * d.V (d.k j) +
    (d.e i * d.Xe (d.q i) + d.f i * d.Xf (d.q i)) * d.Y (d.k j)

variable (l b : F → F)

def queryTable (x : F) := ![l x*d.A x,l x*d.C x,l x*d.B x,l x*d.Xe x,l x*d.Xf x]
def keyTable (x : F) := ![b x*d.L x,b x*d.V x,b x*d.Y x]

section
variable [DecidableEq I]
def chunk (i : I) := u.filter fun j => d.owner j = i
def queryPrice (i : I) :=
  ![∑ j ∈ chunk d u i, d.e i * (b (d.k j) * d.L (d.k j)),
    ∑ j ∈ chunk d u i, d.f i * (b (d.k j) * d.L (d.k j)),
    ∑ j ∈ chunk d u i, d.e i * (b (d.k j) * d.V (d.k j)),
    ∑ j ∈ chunk d u i, d.e i * (b (d.k j) * d.Y (d.k j)),
    ∑ j ∈ chunk d u i, d.f i * (b (d.k j) * d.Y (d.k j))]

/--
id: F5663
from: [I0762, F5649, F5653, F5662]
keywords: [tile factor, query table, repeated record, zero extension]

Five columns recover the sum with separate tile multipliers even
on repeated, off-tile and unknown addresses.
-/
theorem query (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (msg s d.q (queryPrice d u b) (queryTable d l)).coeff 4 =
      ∑ j ∈ u, term d j * l (d.q (d.owner j)) * b (d.k j) := by
  rw [(target ..).1,← sum_fiberwise_of_maps_to valid]
  refine sum_congr rfl fun i _ => ?_
  simp only [Fin.sum_univ_succ,queryPrice,queryTable,Matrix.cons_val_zero,
    Matrix.cons_val_succ,Finset.univ_eq_empty,Finset.sum_empty,add_zero,chunk,
    sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  simp only [term,(mem_filter.mp hj).2]
  ring

end

variable (θ : I → F) (r : F)
def keyPrice (j : J) :=
  let i := d.owner j
  ![θ i * (d.e i + r*d.f i), θ i * r^2 * d.e i, θ i * r^3 * (d.e i + r*d.f i)]

/--
id: F5664
from: [I0762, F5649, F5655, F5663]
keywords: [key coefficient, sequential table, terminal transfer, no correction]

The entire query weight claim is the middle coefficient of the
three-column key message. Each key alone fixes its dense weight.
-/
theorem transfer [DecidableEq I] (valid : ∀ j ∈ u, d.owner j ∈ s) :
    (∑ i ∈ s, θ i * price (queryPrice d u b) r i) =
      (msg u d.k (keyPrice d θ r) (keyTable d b)).coeff 2 := by
  have eval (w : Fin 5 → F) :
      (first w).eval r = w 0+r*w 1+r^2*w 2+r^3*w 3+r^4*w 4 := by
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
id: F5665
from: [I0762, F5640, F5656, F5664]
keywords: [one label projection, joint point, private cut, zero unit]

Only a single linear combination of label vectors remains at
the second terminal for each pair of endpoint points.
-/
theorem leaf (φ : J → F) (σ : F) :
    (∑ j ∈ u, φ j * price (keyPrice d θ r) σ j) =
      ∑ j ∈ u, let i := d.owner j
        φ j * θ i * ((1+σ^2*r^3)*(d.e i+r*d.f i)+σ*r^2*d.e i) := by
  refine sum_congr rfl fun j _ => ?_
  simp [price,keyPrice,first,Fin.sum_univ_succ]
  ring

/--
id: F5666
from: [I0762, F5658, E05381, E05383]
keywords: [packed tuple, extension basis, label columns, public orientation]

With a linear pair embedding the projected labels separate into
the two orientation-specific slopes. The last addend depends
only on the public orientation flag.
-/
theorem split (g u a b eH fH eL fL o : F) :
    g+u*eH+a*(fH+u*eL)+b*(fL+u*o) =
    g+(u*eH+a*fH)+(a*u*eL+b*fL)+b*u*o := by ring

/--
id: F5667
from: [I0762, F2983, F2984, O0407, E05380]
keywords: [dictionary size, paired head, multiscale, causal triangle]

With h head pairs and half-length m, eight dyadic levels use
four times as many dictionary rows per side as one full time
address per head. The paired rectangle includes every diagonal.
-/
theorem size (h m : ℕ) :
    let n := m+m
    8*(2*h*m) = 4*(2*h*n) ∧ h*(n*(n+1)) = (2*h)*(n*(n+1)/2) := by
  dsimp only
  constructor
  · ring
  have eq : (m+m)*(m+m+1) = 2*(m*(m+m+1)) := by ring
  rw [eq,Nat.mul_div_cancel_left _ (by decide : 0 < 2)]
  ring

end
end Akita.PairedScatter
