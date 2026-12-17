import Akita.OneWeight
import Mathlib.Data.Int.ConditionallyCompleteOrder
import Mathlib.Data.Finset.Max

/-! I0577. Integer potentials for narrow registered matrices. -/
namespace Akita.AxisOffsets
open Finset
variable {I J : Type*} (w : I → J → ℤ) (l u : ℤ)

def fits (a : I → ℤ) (t : J → ℤ) : Prop :=
  ∀ i j, l ≤ w i j - a i + t j ∧ w i j - a i + t j ≤ u

def edge (i k : I) (j : J) := w k j-w i j+u-l

inductive Trip (o : I) : I → ℤ → Prop
| start : Trip o o 0
| step {i : I} {z : ℤ} (h : Trip o i z) (j : J) (k : I) : Trip o k (z+edge w l u i k j)

/--
id: F3868
from: [I0577, F3861, E04056, E04057]
keywords: [integer potentials, column interval, difference constraints, finite matrix]

The column offsets exist exactly when all the induced row inequalities
hold. One minimizing upper endpoint on each column is enough.
-/
theorem columns [Fintype I] [Nonempty I] (a : I → ℤ) :
    (∃ t, fits w l u a t) ↔ ∀ i k j, a k ≤ a i + edge w l u i k j := by
  constructor
  · rintro ⟨t,h⟩ i k j
    have x := h i j
    have y := h k j
    unfold edge
    omega
  intro h
  have b (j : J) : ∃ v : ℤ, ∀ i, l ≤ w i j - a i + v ∧ w i j - a i + v ≤ u := by
    obtain ⟨i,_,hi⟩ := exists_min_image univ (fun i => a i+u-w i j) univ_nonempty
    refine ⟨a i+u-w i j, fun k => ?_⟩
    have top := hi k (mem_univ _)
    have left := h i k j
    unfold edge at left
    omega
  choose t ht using b
  exact ⟨t, fun i j => ht j i⟩

/--
id: F3869
from: [I0577, F3868, E04057]
keywords: [potential difference, telescoping, alternating walk, necessary condition]

A path bounds a difference of potentials, including paths revisiting
the same row, column or entry.
-/
theorem along (a : I → ℤ) (h : ∀ i k j, a k ≤ a i + edge w l u i k j)
    {o i : I} {z : ℤ} (p : Trip w l u o i z) :
    a i ≤ a o+z := by
  induction p with
  | start => simp
  | @step i z _ j k ih =>
    have e := h i k j
    omega

/--
id: F3870
from: [I0577, F3868, F3869, E04057]
keywords: [alternating cycle, signed width, integer path minimum, lossless offset]

Checking every closed walk at one fixed origin characterizes feasible
integer offsets. Returning by a fixed column bounds every path set below.
-/
theorem criterion [Fintype I] (o : I) (b : J) :
    (∃ a t, fits w l u a t) ↔ ∀ z, Trip w l u o o z → 0 ≤ z := by
  letI : Nonempty I := ⟨o⟩
  constructor
  · rintro ⟨a,t,h⟩ z path
    have x := along w l u a ((columns w l u a).mp ⟨t,h⟩) path
    omega
  intro h
  let S (i : I) := {z | Trip w l u o i z}
  have live (i : I) : (S i).Nonempty := ⟨_, Trip.step Trip.start b i⟩
  have bound (i : I) : BddBelow (S i) := by
    refine ⟨-edge w l u i o b, ?_⟩
    intro z hz
    have q := h _ (Trip.step hz b o)
    omega
  let a (i : I) := sInf (S i)
  refine ⟨a,(columns w l u a).mpr ?_⟩
  intro i k j
  have p : Trip w l u o i (a i) := Int.csInf_mem (live i) (bound i)
  exact csInf_le (bound k) (show a i + edge w l u i k j ∈ S k from Trip.step p j k)

/--
id: F3871
from: [I0577, F3870, E04056]
keywords: [four cycle, rectangular contrast, signed width, obstruction]

A single rectangle can exclude a width, even if the two axes each
carry an arbitrary vector of integer offsets.
-/
theorem rectangle (a : I → ℤ) (t : J → ℤ) (h : fits w l u a t)
    (i k : I) (j v : J) :
    |(w i j-w k j) - (w i v-w k v)| ≤ 2*(u-l) := by
  have A := h i j
  have B := h k j
  have C := h i v
  have D := h k v
  rw [abs_le]
  omega

/--
id: F3872
from: [I0575, I0577, F3822, F3862, E04056]
keywords: [row offset, column offset, public correction, model evaluation]

Project the two offsets on their own axes. The equality requires no
normalization or inversion of the direction coefficients.
-/
theorem projected {A : Type*} [CommRing A] [Fintype I] [Fintype J]
    (B : I → J → A) (p a : I → A) (c t : J → A) :
    (∑ i, ∑ j, p i*c j*(B i j+a i-t j)) =
      (∑ i, ∑ j, p i*c j*B i j) +
        (∑ i, p i*a i)*(∑ j, c j) - (∑ i, p i)*(∑ j, c j*t j) := by
  have expand (x : I → A) (y : J → A) :
      (∑ i, x i) * (∑ j, y j) = ∑ i, ∑ j, x i*y j := by
    rw [sum_mul]
    simp only [mul_sum]
  rw [expand,expand,← sum_add_distrib,← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_add_distrib,← sum_sub_distrib]
  exact sum_congr rfl fun j _ => by ring

end Akita.AxisOffsets
