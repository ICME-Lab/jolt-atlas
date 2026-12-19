import Akita.Q4PrefixRead

/-! I0821. Precisely the public data used by the score product. -/
namespace Akita.Q4ScoreView
open Q4Field Q4State Q4Packing Q4List Q4ListValues Q4ListProduct Finset
open scoped Q4Field
noncomputable section

structure Public where
  rows : Finset Pos
  ids : Pos → Finset Q4Screen.Word
  raw : Pos → Q4Screen.Word → ℤ
  step : Pos → ℤ
  norm : Pos → ℤ
  error : Pos → ℤ
  order : List Item

variable {k : ℕ} {a : Candidate k} {v : Public}
structure Matches (v : Public) (a : Candidate k) : Prop where
  rows : v.rows=active a
  ids : ∀ t ∈ active a, v.ids t=(page a t).ids
  raw : ∀ t ∈ active a, ∀ j ∈ (page a t).ids, v.raw t j=(page a t).raw j
  step : ∀ t ∈ active a, v.step t=(page a t).header.step
  norm : ∀ t ∈ active a, v.norm t=(page a t).header.norm
  error : ∀ t ∈ active a, v.error t=(page a t).header.error

def listed (v : Public) :=
  v.order.Nodup ∧ v.order.toFinset=v.rows.sigma v.ids ∧ v.order.length≤524288

def start (v : Public) (x : Seed) (b z c : E) := c*z+∑ t ∈ v.rows,
  ((∑ j ∈ v.ids t, tag v.order x ⟨t,j⟩*(v.raw t j:E))+
    x.2 t*b*((v.error t:E)-(z+(v.step t:E))^2*(v.norm t:E)))

/--
id: F6932
from: [I0821, F6059, F6066]
keywords: [score list, active rows, unique keys, public capacity]

The verifier can establish the ordered support using just the
active headers and list. Inactive rows are unrestricted.
-/
theorem ordered (m : Matches v a) (g : listed v) : Ordered a v.order := by
  refine ⟨g.1,g.2.1.trans ?_,g.2.2⟩
  rw [m.rows,entries]
  ext j
  simp only [mem_sigma]
  exact and_congr_right fun h => by rw [m.ids _ h]

/--
id: F6933
from: [I0821, F6073, F6932]
keywords: [score sumcheck, public start, active shortlist, adaptive cross]

Only listed scores in active rows and three public header
quantities enter the start. The coarse vector is never read.
-/
theorem claim (m : Matches v a) (x : Seed) (b z c : E) :
    start v x b z c=goal a v.order x b z c := by
  rw [start,goal,m.rows]
  refine congrArg (c*z+·) (sum_congr rfl fun t ht => ?_)
  rw [rowGoal,announced,m.ids _ ht,m.error _ ht,m.step _ ht,m.norm _ ht]
  exact congrArg (·+_) (sum_congr rfl fun j hj => by rw [m.raw t ht j hj])

end
end Akita.Q4ScoreView
