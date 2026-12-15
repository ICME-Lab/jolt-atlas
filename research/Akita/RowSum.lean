import Akita.VirtualLow
import Akita.LinearPlanes
import Akita.Routed

/-! I0247. Keep Boolean time as an inner sum after the low row rounds.
The model needs a common row point and can admit several time vectors. -/
namespace Akita.RowSum
noncomputable section
open Finset Polynomial TraceInputs Transcript Suffix Tagged RowCheck
variable {F I T K M : Type*} [Field F] [Fintype I] [Fintype T] [Fintype K] [Fintype M]

/--
id: F1625
from: [I0247, F1616]
keywords: [rotary embedding, time weights, sine, cosine, pair transpose]

The coefficient at a new row for one pair of raw products can use
two public contractions computed before the time loop. -/
theorem pair (a d u v b c s : F) :
    u*(b*(c*a+s*d)) + v*(b*(c*d-s*a)) =
      b*(c*(u*a+v*d) + s*(u*d-v*a)) := by
  have h := VirtualLow.pair c s a d u v
  calc
    _ = b*((c*a+s*d)*u+(c*d-s*a)*v) := by ring
    _ = _ := by rw [← h]; ring

/--
id: F1626
from: [I0247]
keywords: [partial sumcheck, row interpolation, separable coefficient, public time vector]

After the row folds only the second family requires a new time vector.
No division or normalization of either contraction is needed. -/
theorem partialRow (u a : I → F) (b : T → F) (w x y : T → I → F) :
    (∑ t, ((∑ i, u i*(b t*a i)) * (∑ i, u i*x t i) +
           (∑ i, u i*(b t*w t i)) * (∑ i, u i*y t i))) =
      (∑ i, u i*a i) * (∑ t, b t*(∑ i, u i*x t i)) +
      ∑ t, (b t*(∑ i, u i*w t i))*(∑ i, u i*y t i) := by
  have distribute (v : I → F) (t : T) :
      (∑ i, u i*(b t*v i)) = b t*(∑ i, u i*v i) := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  simp_rw [distribute, sum_add_distrib]
  congr 1
  rw [mul_sum]
  exact sum_congr rfl fun t _ => by ring

/--
id: F1627
from: [I0247, F0635]
keywords: [common row point, grouped matrix products, multiple time weights]

An arbitrary time vector for each piece still leaves one common row
projection per matrix. The feature axis is shared over padding. -/
theorem pieces (u : I → F) (tag : M → F) (b : M → T → F)
    (w : M → I → K → F) (x : M → T → K → F) :
    (∑ m, tag m * (∑ t, b m t * ∑ i, u i * ∑ k, w m i k*x m t k)) =
    ∑ m, ∑ k, (∑ i, u i*w m i k) * (tag m * ∑ t, b m t*x m t k) := by
  exact sum_congr rfl fun m _ => Routed.tile u (b m) (w m) (x m) (tag m)

/--
id: F1628
from: [I0247, F1077, F1598]
keywords: [arbitrary time vector, folded slice, selector, degree bound]

Once every other bit of the public vector has been fixed or folded,
the remaining pair has affine interpolation. With seven selector bits
and two additional affine factors the total degree is at most ten. -/
theorem timeDegree (w : Row 7 → F) (bits : Fin 7 → F[X]) (pair : F × F)
    (s u : F[X]) (ds : s.natDegree ≤ 1) (du : u.natDegree ≤ 1)
    (h : ∀ i, (bits i).natDegree ≤ 1) :
    (selector w bits * LinearPlanes.line pair * s * u).natDegree ≤ 10 :=
  routeDegree w bits _ s u (LinearPlanes.degreeLine pair) ds du h

variable [Fintype F] [DecidableEq F]
/--
id: F1629
from: [I0247, F0745, F1599]
keywords: [conditional soundness, partial sumcheck, adaptive messages, residual error]

For a fixed nonzero incoming discrepancy, charging only seven row
rounds leaves a numerator of 184 for column, feature, time and row
checks together. Correct degree bounds and authentic terminals are
assumptions. Earlier lookup errors and commitment security are extra. -/
theorem risk (q : Good F 1) (c : Good F 2) (u : Good F 9)
    (z : F) (nz : z ≠ 0) (s : Messages F 1 7)
    (col : V F 7 → Messages F 1 20)
    (feat : V F 7 → V F 20 → Messages F 2 10)
    (time : V F 7 → V F 20 → V F 10 → Messages F 9 10)
    (a : Finset (V F 7 × V F 20 × V F 10 × V F 10))
    (ok : ∀ r ∈ a, run (time r.1 r.2.1 r.2.2.1)
       (run (feat r.1 r.2.1) (run (col r.1) (run s z r.1) r.2.1) r.2.2.1) r.2.2.2 = 0) :
    bound (Q F) 184 a := by
  refine appendRisk (d:=170) q s _ nz _ ?_
  intro r nr
  refine appendRisk (d:=130) q (col r) _ nr _ ?_
  intro v nv
  refine appendRisk (d:=100) c (feat r v) _ nv _ ?_
  intro x nx
  refine EmbeddingLink.transcript u (time r v x) _ nx _ ?_
  intro y hy
  exact ok (r,v,x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

end
end Akita.RowSum
