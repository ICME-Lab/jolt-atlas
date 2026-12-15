import Akita.RowSum
import Akita.MaverickProducts
import Akita.Reciprocals

/-! I0252. Keep the local row points and role vectors until their common
reduction. The terminal requires a shared row and piece basis but allows
a different scalar on the input side of every disjoint layer segment. -/
namespace Akita.Reunite
open Finset TraceInputs Transcript Suffix Tagged RowCheck
noncomputable section
variable {F B I J K : Type*} [Field F] [Fintype B] [Fintype I] [Fintype J] [Fintype K]

/--
id: F1638
from: [I0248, I0252]
keywords: [common role, zero marker, direct output, joint sumcheck]

The ordinary output need not be replicated in storage. It is constant
along the role axis and its coefficient selects one Boolean role. -/
theorem marker [DecidableEq J] (j₀ : J) (a n : I → F)
    (g d : J → F) (u v : J → I → F) :
    (∑ i, a i * (n i + ∑ j, (g j * u j i + d j * v j i))) =
    ∑ i, ∑ j, ((a i * (if j = j₀ then 1 else 0)) * n i +
      (a i * g j) * u j i + (a i * d j) * v j i) := by
  refine sum_congr rfl fun i _ => ?_
  simp [sum_add_distrib, mul_add, mul_sum, mul_assoc, add_assoc]

/--
id: F1639
from: [I0248, I0252]
keywords: [multilinear extension, layer coefficient, common row, separable weight]

A separable public table at the new point supplies a product of two
small contractions even if the local role weights are arbitrary. -/
theorem separate (r a : I → F) (y g : J → F) (c : F) :
    (∑ i, ∑ j, (r i * y j) * (c * a i * g j)) =
    c * (∑ i, r i * a i) * (∑ j, y j * g j) := by
  conv_rhs => lhs; rw [mul_sum]
  rw [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun j _ => by ring

/--
id: F1640
from: [I0248, I0252]
keywords: [routed projection, shared role point, disjoint columns, matrix input]

For a fixed client the common row and role weights act on the model.
Each layer's remaining coefficient acts only on its own input columns.
The same formula admits unused roles and zero input segments. -/
theorem routed (r : I → F) (y : J → F) (c : B → F)
    (w : B → J → I → K → F) (x : B → K → F) :
    (∑ b, c b * ∑ j, y j * ∑ i, r i * ∑ k, w b j i k * x b k) =
    ∑ b, ∑ k, (∑ j, y j * ∑ i, r i * w b j i k) * (c b * x b k) := by
  refine sum_congr rfl fun b _ => ?_
  simp only [mul_sum, sum_mul]
  rw [sum_comm (s := (univ : Finset K))]
  refine sum_congr rfl fun j _ => ?_
  rw [sum_comm (s := (univ : Finset K))]
  refine sum_congr rfl fun i _ => ?_
  exact sum_congr rfl fun k _ => by ring

/--
id: F1641
from: [I0248, I0252]
keywords: [shared down, direct input, singleton polynomial, common basis]

When each shared down piece has its own columns, its role multiplier
moves to those inputs while preserving the coefficient of the joint sum. -/
theorem singleton (c : F) (y : J → F) (w : J → K → F) (x : K → F) :
    c * (∑ j, y j * ∑ k, w j k * x k) =
    ∑ j, ∑ k, w j k * (c * y j * x k) := by
  simp only [mul_sum]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

variable [Fintype F] [DecidableEq F] [DecidableEq B]
abbrev Coins (F B : Type*) := (B → F) × V F 14 × V F 20

/--
id: F1642
from: [I0252, F0534, F0745, F0945, F1599]
keywords: [adaptive sumcheck, layer mixture, fixed client, conditional error]

Once the discrepancy vector is fixed and nonzero, independent linear
mixing followed by fourteen row and role rounds and twenty column
rounds costs at most 69 field units. The differences may depend on
earlier draws. Final reads must be authentic. -/
theorem common (ok : Good F 1) (e : B → F) (bad : ∃ b, e b ≠ 0)
    (a : Finset (Coins F B))
    (rows : (B → F) → Messages F 1 14)
    (cols : (B → F) → V F 14 → Messages F 1 20)
    (pass : ∀ t ∈ a, run (cols t.1 t.2.1)
       (run (rows t.1) (AffineBatch.form e t.1) t.2.1) t.2.2 = 0) :
    bound (Q F) 69 a := by
  obtain ⟨b,hb⟩ := bad
  let lost := univ.filter (fun t => AffineBatch.form e t = 0)
  have early : bound (Q F) 1 lost := by
    apply Reciprocals.affine 0 e b hb
    exact fun t ht => by rw [zero_add, (mem_filter.mp ht).2]
  refine Suffix.join a lost _ 1 68 early ?_
  intro t ht
  have nz : AffineBatch.form e t ≠ 0 := fun h => ht (mem_filter.mpr ⟨mem_univ _,h⟩)
  refine appendRisk (d:=40) ok (rows t) _ nz _ ?_
  intro r hr
  refine EmbeddingLink.transcript ok (cols t r) _ hr _ ?_
  exact fun q hq => pass (t,r,q) (mem_filter.mp (mem_filter.mp hq).2).2

/--
id: F1643
from: [I0252, F1599, F1642]
keywords: [partial row reduction, first discrepancy, adaptive layers, conditional error]

Focus on one false layer already fixed before its seven local rounds.
If its difference survives, later layers may be arbitrary but may
not erase that coordinate before the fresh mixture. The bound excludes
the preceding occurrence proof and all authentication errors. -/
theorem afterLocal (ok : Good F 1) (z : F) (nz : z ≠ 0) (s : Messages F 1 7)
    (b : B) (e : V F 7 → B → F) (keep : ∀ v, e v b = run s z v)
    (a : Finset (V F 7 × Coins F B))
    (rows : V F 7 → (B → F) → Messages F 1 14)
    (cols : V F 7 → (B → F) → V F 14 → Messages F 1 20)
    (pass : ∀ t ∈ a, run (cols t.1 t.2.1 t.2.2.1)
       (run (rows t.1 t.2.1) (AffineBatch.form (e t.1) t.2.1) t.2.2.1) t.2.2.2 = 0) :
    bound (Q F) 83 a := by
  classical
  refine appendRisk (d:=69) ok s _ nz _ ?_
  intro v nv
  refine common ok (e v) ⟨b,by rw [keep]; exact nv⟩ _ (rows v) (cols v) ?_
  intro t ht
  apply pass (v,t)
  unfold sectionAt at ht
  simp only [mem_filter] at ht
  exact ht.2

end
end Akita.Reunite
