import Akita.Reciprocals
import Akita.CommonColumns

/-! I0404. Separate low-bit payload and outer scale tables.
All products and all additions here are exact. -/
namespace Akita.GroupScales
open Finset
noncomputable section
variable {I T G J R : Type*} [CommRing R] [Fintype I] [Fintype T] [Fintype G] [Fintype J]

def affine (s b : I → G → R) (z : I → G → J → R) (i : I) (g : G) (j : J) :=
  s i g * z i g j + b i g
def prod (w : I → G → J → R) (x : T → G → J → R) (i : I) (t : T) :=
  ∑ g, ∑ j, w i g j * x t g j
def row (u : I → R) (w : I → G → J → R) (g : G) (j : J) :=
  ∑ i, u i * w i g j
def lane (v : J → R) (w : I → G → J → R) (i : I) (g : G) :=
  ∑ j, v j * w i g j

omit [Fintype I] [Fintype G] [Fintype J] in
/--
id: F2709
from: [I0404, I0038, I0053, E02805]
keywords: [affine quantization, signed codes, zero point, group offset]

A separate center per row and group moves into its offset. -/
theorem center (s b c : I → G → R) (z : I → G → J → R) :
    affine s b z =
      affine s (fun i g => b i g + s i g*c i g) (fun i g j => z i g j-c i g) := by
  funext i g j
  unfold affine
  ring

/--
id: F2710
from: [I0404, F0946, F2611, E02805]
keywords: [output projection, row projection, double contraction, sumcheck]

The projected output uses a single product per group and lane
after two independent outer contractions. -/
theorem project (w : I → G → J → R) (x : T → G → J → R) (u : I → R) (v : T → R) :
    ∑ i, u i * ∑ t, v t * prod w x i t =
      ∑ g, ∑ j, row u w g j * row v x g j := by
  simp only [prod,row,sum_mul_sum]
  simp only [mul_sum]
  conv_lhs =>
    arg 2
    ext i
    rw [sum_comm]
  rw [sum_comm]
  refine sum_congr rfl fun g _ => ?_
  conv_lhs =>
    arg 2
    ext i
    rw [sum_comm]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F2711
from: [I0404, F2180, F2188, F2709, F2710, E02805]
keywords: [group scale, lane mask, terminal point, zero point, Akita]

Every row uses the same lane mask after contraction.
The offset is multiplied by the sum of that mask. -/
theorem terminal (s b : I → G → R) (z : I → G → J → R)
    (u : I → R) (gates : G → R) (v : J → R) :
    ∑ g, gates g * ∑ j, v j * row u (affine s b z) g j =
      ∑ g, gates g * ∑ i, u i * (s i g * lane v z i g + b i g * ∑ j, v j) := by
  refine sum_congr rfl fun g _ => ?_
  simp only [affine,row,lane,mul_sum,mul_add]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  simp only [← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

/--
id: F2712
from: [I0404, F2711, E02805]
keywords: [block FP8, shared row scale, tensor mask, common low axes]

A common scale across a tile exposes both low axes inside a
single read when the public row weights also split. -/
theorem tile {A : Type*} [Fintype A] (s : I → G → R) (z : I → A → G → J → R)
    (u : I → R) (r : A → R) (v : J → R) (gates : G → R) :
    ∑ g, gates g * ∑ i, ∑ a, (u i*r a) * (s i g * lane v (z i) a g) =
      ∑ g, gates g * ∑ i, u i * s i g * ∑ a, r a * ∑ j, v j * z i a g j := by
  simp only [lane,mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ =>
    sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

variable {F : Type*} [Field F]

/--
id: F2713
from: [I0404, F0946, F2710, E02805]
keywords: [grouped product, fixed discrepancy, two masks, conditional soundness]

The rank-one count applies to fixed exact outputs regardless of
the factorization of the scales, given the correct terminal reads. -/
theorem missed [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq T]
    (w : I → G → J → F) (x : T → G → J → F) (y : I → T → F) (ne : y ≠ prod w x)
    (accepted : Finset ((T → F) × (I → F)))
    (eq : ∀ a ∈ accepted, (∑ i, a.2 i * ∑ t, a.1 t * y i t) =
      ∑ g, ∑ j, row a.2 w g j * row a.1 x g j) :
    Suffix.bound (Suffix.Q F) 2 accepted := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
  obtain ⟨t,ht⟩ := Function.ne_iff.mp hi
  apply Reciprocals.rankOne 0 (y-prod w x) i t (sub_ne_zero.mpr ht)
  intro a ha
  have check := eq a ha
  rw [← project] at check
  simp only [Pi.sub_apply,mul_sub,sum_sub_distrib,zero_add]
  exact sub_eq_zero.mpr check

end
end Akita.GroupScales
