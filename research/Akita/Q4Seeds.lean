import Akita.Q4Triple

/-! I0792. Apply the three projected statistics to a fixed range
discrepancy. Neither the candidate nor the plan can use the seed. -/
namespace Akita.Q4Seeds
open Q4Field Q4Bank Q4Pairing Q4Prior Q4Contraction Q4Sheet Q4Scatter
  Q4State Q4Tape Finset Suffix
open scoped Q4Field
noncomputable section

variable {k : ℕ} (a : Candidate k) (d : Plan)
def place (v : Place → E) := fill univ Q4Stage.position v

/--
id: F6176
from: [I0792, F6054, F6158, F6172, F6175]
keywords: [three arrays, common seed, active rows, aggregate discrepancy]

The two tags and the shared shift operate on three arrays
whose entries use no component of this 20-entry draw.
-/
theorem actual (c : Seed) :
    err a d c=Q4Triple.eval (place (cross a d)) (place (norm a d))
      (place (jumpDiff a d)) c := by
  simp only [err,Q4RowFold.err,Q4Triple.eval,Q4Triple.combo,
    place,atPoint,b,g,mixB,mixG,z,mul_sum,←sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F6177
from: [I0792, F6051, F6143, F6175, F6176]
keywords: [wrong statistic, full table, fixed residual, projection]

A fixed wrong row protects the entire error against any earlier
range residual. The selected row does not depend on the seed.
-/
theorem protect (bad : ¬ All a d) : ChallengeRuns.protectedAt 19 (err a d) := by
  have e : err a d=Q4Triple.eval (place (cross a d)) (place (norm a d))
      (place (jumpDiff a d)) := funext (actual a d)
  rw [e]
  apply Q4Triple.price
  by_contra h
  push Not at h
  apply bad
  intro u
  have g := h (Q4Stage.position u)
  simp only [place,atSite _ _ _ Q4Stage.injective.injOn (mem_univ u)] at g
  exact g

variable {Ω : Type*} [Fintype Ω] {P : Ω → Prop}

/--
id: F6178
from: [I0792, F5891, F6177, E05600]
keywords: [residual, all statistic equations, common tape, nineteen units]

The earlier discrepancy is recovered simultaneously with the
zero arrays, before using any of the word-tree conclusions.
-/
theorem cost (x : Draw Ω Seed) (v : Ω → Candidate k) (m : Ω → Plan)
    (old : Ω → E) (fv : Fixed x v) (fm : Fixed x m) (fo : Fixed x old)
    (ok : ∀ w, P w → old w+err (v w) (m w) (x.get w)=0) :
    Cost (Q E) 19 P (fun w => old w=0 ∧ All (v w) (m w)) := by
  apply exchange x
  intro w t hit
  have e (y) (h : y ∈ t) : old w+err (v w) (m w) y=0 := by
    have a := ok _ (hit y h).1
    rwa [fv,fm,fo,x.read] at a
  by_cases good : All (v w) (m w)
  · have empty : t=∅ := by
      apply eq_empty_of_forall_notMem
      intro y h
      apply (hit y h).2
      rw [fo,fv,fm]
      refine ⟨?_,good⟩
      have zero : err (v w) (m w) y=0 := by
        apply sum_eq_zero
        intro u _
        obtain ⟨f,g,l⟩ := good u
        simp [Q4RowFold.err,f,g,l]
      simpa only [zero,add_zero] using e y h
    simp [bound,empty]
  exact protect _ _ good (old w) t e

end
end Akita.Q4Seeds
