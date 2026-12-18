import Akita.HeadMidpoint
import Akita.AnchorOrigin

/-! I0773. Each correction reads the same time once as a query
and once as a key. The remaining anchor term is a known offset. -/
namespace Akita.MirrorPrice
open Finset ZeroColumns AxisTransfer
noncomputable section
variable {F I J T : Type*} [Field F]

/--
id: F5774
from: [I0773, F5743, F5770, E05466]
keywords: [anchor default, diagonal mirror, head mismatch, correction key]

For a valid query, the diagonal and anchor terms depend only
on matching its owner. The primary key contributes its difference
only when the head is matched and the key is valid.
-/
theorem correction [DecidableEq T] (p g h : T) (ok : Prop) [Decidable ok]
    (t B X D Y A U r s : F) :
    (if g=h ∧ g=p ∧ ok then t*X*(2*s*(Y-A)) else 0) +
      (if g=g ∧ g=p then t*B*(D-U) else 0) +
      (if g=p ∧ g=p then t*X*((2*s-r)*A) else 0) =
    if g=p then
      t*(B*(D-U)+X*(2*s*(if g=h ∧ ok then Y else A)-r*A)) else 0 := by
  by_cases e : g=p
  · subst p
    by_cases f : g=h <;> by_cases z : ok <;> simp [f,z] <;> ring
  simp [e]

/--
id: F5775
from: [I0773, F5743, F5774]
keywords: [current record, primary key, two columns, centered projection]

The current primary uses exactly the same two difference
columns as the correction list.
-/
theorem primary (c B X V U Y A r : F) :
    B*c*(V-U)+X*(c*r)*(Y-A) = c*(B*(V-U)+X*(r*(Y-A))) := by
  ring

def extra (w : I → Fin 2 → F) (z : I → F) (i : I) : Fin 2 → F :=
  ![w i 0,w i 1+z i]

variable (s : Finset I) (w : I → Fin 2 → F) (z θ : I → F) (ρ : F)

/--
id: F5776
from: [I0773, F5649, F5746, F5774]
keywords: [known price offset, second query column, anchor coefficient]

The owner-only contribution changes just one column of the
first message. No dummy address in the key table is needed.
-/
theorem message (q : I → F) (f : F → Fin 2 → F) :
    (msg s q (extra w z) f).coeff 1 =
      (msg s q w f).coeff 1 + ∑ i ∈ s, z i*f (q i) 1 := by
  rw [(target ..).1,(target ..).1,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp [extra,Fin.sum_univ_succ]
  ring

/--
id: F5777
from: [I0773, F5748, F5776]
keywords: [second table, known price, scalar offset, diagonal mirror]

At a fresh query evaluation subtract a known contraction. Only
the primary and mirror edges reach the key-side polynomial.
-/
theorem transfer [DecidableEq I] (d : Data I J F 1 1) (u : Finset J)
    (valid : ∀ j ∈ u, d.owner j ∈ s) (b : F → F) :
    (∑ i ∈ s, θ i * price (extra (queryPrice d u b) z) ρ i) =
      (msg u d.k (keyPrice d θ ρ) (keyTable d b)).coeff 1 +
      ρ * ∑ i ∈ s, θ i*z i := by
  rw [← AxisTransfer.transfer d s u b θ ρ valid,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp [price,first,extra,Fin.sum_univ_succ]
  ring

/--
id: F5778
from: [I0773, F5749, F5750, F5775, F5777]
keywords: [key price, diagonal, complementary tags, scale factor]

For primary or mirror edges the two multipliers are independent.
A current edge uses c,cr, a correction primary uses 0,2st and
its diagonal read uses t,0, all with their owner complement.
-/
theorem diagonal (d : Data I J F 1 1) (j : J) (x y σ : F)
    (edge : ∀ l v, d.H j l v = if l=v then (if l.val=0 then x else y) else 0) :
    price (keyPrice d θ ρ) σ j =
      θ (d.owner j) * (x+y*ρ*σ) := by
  rw [leaf]
  simp [edge,Fin.sum_univ_succ]
  ring_nf
  simp

end
end Akita.MirrorPrice
