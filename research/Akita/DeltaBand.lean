import Akita.Readback

/-! I0398. A moving left boundary, before and after a diagonal write.
Only the new write needs a value vector. -/
namespace Akita.DeltaBand
open Finset Readback
noncomputable section
variable {n : ℕ} {I J R : Type*} [CommRing R] [Fintype I] [Fintype J]

def mask (l : Fin n → Fin n) (i t : Fin n) (x : R) :=
  if l t ≤ i ∧ i < t then x else 0

def pref (w : Fin n → R) (t : Fin n) := ∑ i, if i < t then w i else 0

/--
id: F2678
from: [I0398, F0692, E02784, E02786]
keywords: [sliding window, upper triangle, public prefix, moving endpoint]

A linear read of the transposed strict band uses one moving
endpoint of a public prefix per row. -/
theorem adjoint (l : Fin n → Fin n) (hl : ∀ t, l t ≤ t) (w x : Fin n → R) :
    ∑ i, w i * ∑ t, mask l i t (x t) = ∑ t, (pref w t - pref w (l t)) * x t := by
  simp only [pref,mul_sum,← sum_sub_distrib,sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun t _ => sum_congr rfl fun i _ => ?_
  have := hl t
  unfold mask
  split_ifs <;> first | ring1 | omega

def before (l : Fin n → Fin n) (k : Fin n → I → R) (v : Fin n → R) (t : Fin n) :=
  fun c => ∑ i, mask l i t (k i c * v i)

def after (l : Fin n → Fin n) (k : Fin n → I → R) (v : Fin n → R) (t : Fin n) :=
  fun c => before l k v t c + k t c * v t

def carry (l : Fin n → Fin n) (a b : Fin n → I → R) (i : Fin n) :=
  fun c => b i c + ∑ t, mask l i t (a t c + b t c)

/--
id: F2679
from: [I0398, F2659, F2678, E02784, E02786]
keywords: [rank-one history, transpose, diagonal, Gated DeltaNet, sliding interval]

The pre-write and post-write contractions combine before
transposition. The self term uses only the post-write weight. -/
theorem column (l : Fin n → Fin n) (k a b : Fin n → I → R) (v : Fin n → R) :
    ∑ t, (dot (a t) (before l k v t) + dot (b t) (after l k v t)) =
      ∑ i, v i * dot (k i) (carry l a b i) := by
  have point (c : I) :
      ∑ t, (a t c * before l k v t c + b t c * after l k v t c) =
        ∑ i, v i * (k i c * carry l a b i c) := by
    simp only [before,after,carry,mul_add (b _ c),mul_add (k _ c),mul_add (v _),
      ← add_assoc,sum_add_distrib,mul_sum]
    rw [add_comm (∑ i, v i * (k i c * b i c)),sum_comm
      (f := fun i t => v i * (k i c * mask l i t (a t c + b t c)))]
    congr 1
    · rw [← sum_add_distrib]
      refine sum_congr rfl fun t _ => ?_
      rw [← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold mask
      split <;> ring
    · exact sum_congr rfl fun i _ => by ring
  simp only [dot,← sum_add_distrib,mul_sum]
  rw [sum_comm]
  simp_rw [point]
  rw [sum_comm]

/--
id: F2680
from: [I0398, F2661, F2679, E02784]
keywords: [value projection, projected history, common key, uncommitted state]

The same transposed vector works for every value channel.
The right hand side needs one projection of each update. -/
theorem reduce (l : Fin n → Fin n) (k a b : Fin n → I → R)
    (v : Fin n → J → R) (u : J → R) :
    ∑ j, u j * ∑ t, (dot (a t) (before l k (fun i => v i j) t) +
      dot (b t) (after l k (fun i => v i j) t)) =
      ∑ i, dot u (v i) * dot (k i) (carry l a b i) := by
  simp only [column,mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  simp only [dot,sum_mul,mul_assoc]

/--
id: F2681
from: [I0398, F2666, F2678, F2680, E02786]
keywords: [Gated DeltaNet, virtual carry, sumcheck, public prefix, terminal read]

A separable read of the late carry reduces to the two input
vectors and public time weights at the interval endpoints. -/
theorem terminal (l : Fin n → Fin n) (hl : ∀ t, l t ≤ t)
    (a b : Fin n → I → R) (w : Fin n → R) (z : I → R) :
    ∑ c, z c * ∑ i, w i * carry l a b i c =
      ∑ c, z c * ∑ t, (w t * b t c + (pref w t - pref w (l t)) * (a t c + b t c)) := by
  refine sum_congr rfl fun c _ => ?_
  simp only [carry,mul_add (w _),sum_add_distrib,adjoint l hl]

end
end Akita.DeltaBand
