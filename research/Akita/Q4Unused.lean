import Akita.Q4Enforce

/-! I0792. Logical status of the first thirteen residuals. This does
not change the number of weights in the reader. -/
namespace Akita.Q4Unused
open Q4Choice Q4Sheet Q4Clauses Q4Enforce Q4Field Finset
open scoped Q4Field
noncomputable section
variable {u : Fields} {m : Mode} {s : ℕ}

/--
id: F6131
from: [I0792, F5846, F6128, E05589]
keywords: [selection, redundant bit, indicator, word membership, explicit mask]

After shortness the single sum condition already forces the bits.
Neither the private nor the public branch needs a separate assumption.
-/
theorem bits (a : Short u) (h : tests (pack s u m) 0=0) :
    ∀ i, u.a i=0 ∨ u.a i=1 := by
  rw [equations,Function.comp_apply] at h
  have g : expected s u m 0=0 := Q4Field.constants.1 (h.trans (map_zero inc).symm)
  have b : e m=0 ∨ e m=1 := by cases m <;> simp [e]
  have t := Q4Band.select u.a (e m) (by omega) a.selector (sub_eq_zero.mp g)
  intro i
  rcases b with z|z
  · exact Or.inl (t.1 z i)
  obtain ⟨j,q⟩ := t.2 z
  have r := q (fun k => if k=i then 1 else 0)
  simp [Q4Band.mix] at r
  by_cases same : j=i
  · right
    simpa [same] using r
  left
  simpa [same] using r

/--
id: F6132
from: [I0792, F6127, F6131]
keywords: [logical equivalence, bit removal, active row, retained eleven, conditional]

This is an equivalence of complete row identity sets, conditional
on physical membership. It is not a guarantee about a changed wire.
-/
theorem equivalent (a : Short u) :
    (∀ i, vec (pack s u m) i=0) ↔ (∀ i, tests (pack s u m) i=0) := by
  refine ⟨endTests _,fun h => ?_⟩
  intro i
  refine Fin.addCases (m:=13) (n:=11) (motive:=fun j => vec (pack s u m) j=0) ?_ ?_ i
  · intro j
    rw [vec,Fin.append_left]
    rcases bits a (h 0) j with e|e <;> simp [pack,e]
  intro j
  rw [vec,Fin.append_right,h]

end
end Akita.Q4Unused
