import Akita.EarlyInput
import Akita.AffineChannels

/-! I0456. Move an active-slot lookup endpoint to one triple of
model coordinates. Pre-aggregate by expert, then use the same
hidden direction for Gate, Up and transposed Down. -/
namespace Akita.RoutedFFN
open Finset AffineChannels
variable {T E J L : Type*}
variable {F : Type*} [Field F]

def group [Fintype T] [DecidableEq E] (r : T → E) (w : T → F) (x : T → L → F) (e : E) (l : L) :=
  ∑ t, w t * (if r t=e then x t l else 0)

def small [Fintype L] (A : E → L → F) (M : E → J → L → F) (e : E) (j : J) := dot (A e) (M e j)
def weighted [Fintype E] [Fintype J] (p : E → F) (z : J → F) (P : E → J → F) :=
  ∑ e, p e * ∑ j, z j * P e j
def column [Fintype J] (z : J → F) (M : E → J → L → F) (e : E) (l : L) :=
  ∑ j, z j * M e j l
def marked (f : E → F) (v : L → F) (e : E) (l : L) := f e * v l

/--
id: F3109
from: [I0456, F1583, F1646, F3023, E03215, E03216]
keywords: [raw Gate, Up, expert gathering, sparse aggregation, weighted slot]

One small projected table can be produced from the raw dots on
active slots, with a weight chosen separately for each branch. -/
theorem gather [Fintype T] [Fintype L] [DecidableEq E] (r : T → E) (w : T → F) (x : T → L → F)
    (M : E → J → L → F) (e : E) (j : J) :
    small (group r w x) M e j =
    ∑ t, if r t=e then w t * dot (x t) (M (r t) j) else 0 := by
  simp only [small,group,dot,sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro t _
  by_cases h : r t=e
  · simp [h,mul_sum,mul_assoc]
  · simp [h]

/--
id: F3110
from: [I0456, F1583, F1584, F3022, F3023, F3109, E03215, E03216]
keywords: [routed SwiGLU, projected Down, selected expert, inactive mask, active histogram]

The projected Gate and weighted Up occurrence endpoints use only
the selected slots. Inactive Down projections may be zeroed. -/
theorem active [Fintype T] [Fintype E] [Fintype J] [Fintype L] [DecidableEq E] (r : T → E) (a b : T → F) (x : T → L → F)
    (G U D : E → J → L → F) (f : E → F) (v : L → F) (z : J → F)
    (live : ∀ t, f (r t)=1) :
    (∑ j, z j * ∑ e, (small (group r a x) G e j +
      small (group r b x) U e j * small (marked f v) D e j)) =
    ∑ j, z j * ∑ t, (a t*dot (x t) (G (r t) j) +
      b t*dot (x t) (U (r t) j)*dot v (D (r t) j)) := by
  apply sum_congr rfl
  intro j _
  apply congrArg (fun y => z j * y)
  simp only [gather,sum_mul,← sum_add_distrib]
  rw [sum_comm]
  apply sum_congr rfl
  intro t _
  rw [Finset.sum_eq_single (r t)]
  · simp [small,marked,live,dot]
  · intro e _ ne
    simp [Ne.symm ne]
  · simp

/--
id: F3111
from: [I0456, F1639, F1640, F1644, F3110, E03216]
keywords: [common hidden point, transpose, model query, role projection]

After interpolation of the small tables, the hidden contraction of
each matrix can precede the expert and feature sumcheck. -/
theorem reorder [Fintype E] [Fintype J] [Fintype L] (p : E → F) (z : J → F) (A : E → L → F) (M : E → J → L → F) :
    weighted p z (small A M) = ∑ e, ∑ l, (p e*A e l) * column z M e l := by
  unfold weighted
  apply sum_congr rfl
  intro e _
  simp only [small,dot,column,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun l _ => sum_congr rfl fun j _ => by ring

/--
id: F3112
from: [I0456, F1640, F3111, E03215, E03216, E03217]
keywords: [virtual FFN, model opening, Gate Up Down, projected triple, common direction]

After binding the interpolated Down scalar c, combine its own
check with the other two linear queries using independent noise. -/
theorem triple [Fintype E] [Fintype J] [Fintype L] (p : E → F) (z : J → F) (A B V : E → L → F)
    (G U D : E → J → L → F) (c noise : F) :
    weighted p z (small A G) + c*weighted p z (small B U) +
      noise*weighted p z (small V D) =
    ∑ e, ∑ l, ((p e*A e l) * column z G e l +
      (c*p e*B e l)*column z U e l + (noise*p e*V e l)*column z D e l) := by
  rw [reorder, reorder, reorder]
  simp only [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun e _ => sum_congr rfl fun l _ => by ring

/--
id: F3113
from: [I0456, F3025, F3112, E03216]
keywords: [projected Down claim, binding order, scalar error, mixed test]

A false incoming claim or a false Down value passes the combined
endpoint test at most once for fixed tables and fixed claims. -/
theorem bindDown (target c x y z t u : F)
    (bad : target ≠ x+y*z ∨ c ≠ z)
    (a : target+t*c=x+c*y+t*z) (b : target+u*c=x+c*y+u*z) : t=u := by
  by_cases h : c=z
  · subst c
    have e := add_right_cancel a
    rw [mul_comm z y] at e
    exact (bad.elim (fun f => f e) (fun f => f rfl)).elim
  apply mul_right_cancel₀ (sub_ne_zero.mpr h)
  linear_combination a-b

/--
id: F3114
from: [I0456, F1646, F3112, E03217]
keywords: [expert contractions, common input, selected slot, feature read, route weight]

The two expert weights multiply at the original expert, before
interpolation. The row feature direction is common to both paths. -/
theorem inputRead [Fintype T] [Fintype E] [Fintype L] [DecidableEq E] (r : T → E) (w : T → F) (x : T → L → F)
    (p q : E → F) (v : L → F) :
    (∑ e, ∑ l, (q e*v l) * (p e*group r w x e l)) =
    ∑ t, w t * (q (r t)*p (r t)) * dot (x t) v := by
  have h := EarlyInput.dispatched r (fun e => q e*p e) w v
    (fun _ : Unit => (1:F)) (fun t _ l => x t l)
  simp only [Fintype.sum_unique,mul_one,one_mul] at h
  simp only [dot]
  simp_rw [mul_comm (x _ _) (v _)]
  rw [← h]
  exact sum_congr rfl fun e _ => sum_congr rfl fun l _ => by unfold group; ring

/--
id: F3115
from: [I0456, F1646, F3114, E03217]
keywords: [common query, two masks, normalized input, Gate and Up, Akita]

One linear combination of both mask endpoints needs just one
feature projection of each routed row. -/
theorem inputPair [Fintype T] [Fintype E] [Fintype L] [DecidableEq E] (r : T → E) (a b : T → F) (x : T → L → F)
    (p q : E → F) (v : L → F) (m : F) :
    (∑ e, ∑ l, (q e*v l) * (p e*group r a x e l)) +
    m*(∑ e, ∑ l, (q e*v l) * (p e*group r b x e l)) =
    ∑ t, (a t+m*b t) * (q (r t)*p (r t)) * dot (x t) v := by
  rw [inputRead,inputRead,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun t _ => by ring

/--
id: F3116
from: [I0456, F1644, F3111, F3112, E03217]
keywords: [model orientation, physical matrix, multiple axes, common evaluation]

The terminal of the second reduction is the same three-axis
linear form for any of the registered matrices. -/
theorem model [Fintype E] [Fintype J] [Fintype L] (q : E → F) (v : L → F) (z : J → F) (M : E → J → L → F) :
    (∑ e, ∑ l, (q e*v l)*column z M e l) =
    ∑ e, ∑ j, ∑ l, (q e*z j*v l)*M e j l := by
  apply sum_congr rfl
  intro e _
  simp only [column,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring

variable {K N : Type*}

/--
id: F3117
from: [I0456, F1645, F2180, F3112, E03219, E03220, E03221]
keywords: [Down contraction, multiple clients, low features, block projection, partial synchronization]

One block product at the common low point can serve every
private high feature direction. The support flag is local. -/
theorem downBlock [Fintype L] [Fintype K] (a : L → F) (b : K → F) (D : K → L → F) (m : F) :
    (∑ k, ∑ l, (m*(b k*a l))*D k l) = m*∑ k, b k * dot a (D k) := by
  simp only [dot,mul_sum,mul_assoc]

/--
id: F3118
from: [I0456, F2180, F2181, F2182, F3117, E03221]
keywords: [shared low factor, rank, right vector, factored read, high feature]

Sharing a nonzero low factor preserves exactly the possible
row factorizations of the stacked high directions, even for
a fixed matrix of mixing coefficients. -/
theorem factor [Fintype N] (a : L → F) (b : T → K → F) (w : T → N → F)
    (live : ∃ l, a l ≠ 0) :
    (∃ M : N → K → L → F, ∀ t k l, b t k * a l = ∑ i, w t i * M i k l) ↔
    ∃ H : N → K → F, ∀ t k, b t k = ∑ i, w t i * H i k := by
  obtain ⟨l,nz⟩ := live
  constructor
  · rintro ⟨M,h⟩
    refine ⟨fun i k => M i k l / a l, fun t k => ?_⟩
    apply mul_right_cancel₀ nz
    rw [h, sum_mul]
    apply sum_congr rfl
    intro i _
    rw [mul_assoc,div_mul_cancel₀ _ nz]
  · rintro ⟨H,h⟩
    refine ⟨fun i k l => H i k*a l, fun t k s => ?_⟩
    rw [h,sum_mul]
    exact sum_congr rfl fun i _ => mul_assoc _ _ _

end Akita.RoutedFFN
