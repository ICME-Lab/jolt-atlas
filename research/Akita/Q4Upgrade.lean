import Akita.Q4Prices

/-! I0800. Split the proposed lane's final charge into the
unchanged bill (with only word prices) and the new affine part. -/
namespace Akita.Q4Upgrade
open Q4Field Q4Raw Q4Payable Q4Store Q4LastTag Q4Linear Q4Finish
  Q4Low Q4Signed Q4Tape EntryPrices RowCheck Suffix
open scoped Q4Field
noncomputable section

variable {Ω : Type*} {k : ℕ} (s : Q4Body.Lane k Ω) (m : Changes Ω) (w : Ω)

def tested (x : Raw) : Family → Row 14 → E
  | .inl b => fun _ =>
    (s.range.c b).line w-project
      (Q4NewLeaf.leaf (put (s.r.b.z w) x) (s.r.b.r.get w) ∘ (s.range.c b).index)
      ((s.range.c b).x w)
  | .inr j => fun i => inc (Q4Recover.check (put (s.r.b.z w) x)
      (Q4Raw.ext x) j ((Q4Bits.cube 14).symm i))

def added (x : Raw) :=
  AffineBatch.form (fun i => project (tested s w x i) (m.finish.get w).1) (m.finish.get w).2
def stored := put (s.r.b.z w) (s.r.a w).x=s.r.b.z w

/--
id: F6362
from: [I0800, F6330, F6347, F6349, F6359, F6361]
keywords: [physical reconstruction, delayed leaf, two count charges, 33 rows]

Even fixing arbitrary terminal evaluations and endpoints, each
tested coordinate admits a public scalar and signed coefficient.
-/
theorem each (i : Family) (j : Row 14) : Fits (fun x => tested s w x i j) := by
  cases i with
  | inl b =>
    exact (basic.1 _).minus (probe (fun x =>
      Q4NewLeaf.leaf (put (s.r.b.z w) x) (s.r.b.r.get w) ∘ (s.range.c b).index)
      _ fun _ => Q4Prices.revised _ _ _)
  | inr i => exact Q4Prices.reconstruction _ _ _

/--
id: F6363
from: [I0800, F6343, F6349, F6350, F6362]
keywords: [one signed query, affine constant, unique coefficients, no extra opening]

The entire increment is representable by one unique coefficient
array and scalar at fixed endpoints. This gives a specification
of the charge, independent of their efficient evaluation.
-/
theorem single : ∃! t : E × Coef, ∀ x, added s m w x=due t.1 t.2 x := by
  have ok : Fits (added s m w) :=
    weighted (fun x i => project (tested s w x i) (m.finish.get w).1)
      (m.finish.get w).2 (fun i => probe (fun x => tested s w x i) _ (each s w i))
  obtain ⟨g,a,h⟩ := ok
  refine ⟨(g,a),h,fun t u => ?_⟩
  have e := Q4Payable.unique t.1 g t.2 a ((u 0).symm.trans (h 0))
    (fun i => (u _).symm.trans (h (spike i)))
  exact Prod.ext e.1 e.2

/--
id: F6364
from: [I0800, F6333, F6351, F6363]
keywords: [signed source, same entries, count closure, terminal residual]

At the actual physical table the mixed charge splits exactly
into the old scalar and the proposed increment.
-/
theorem split (h : stored s w) :
    mixed s m w=m.old w+added s m w (s.r.a w).x := by
  have a : tested s w (s.r.a w).x=rows s w := by
    unfold stored at h
    funext i j
    cases i <;> simp only [tested,h] <;> rfl
  rw [Q4LastTag.mixed,Q4Projection.mix,added,a]

variable {I : Type} [Fintype I] (v : Q4Bill.Lane k Ω I) (f : Ω → File)
def merged (w : Ω) := stored v.b w ∧ ∃ g a b c,
  (Low v.q w → due g a (v.b.r.a w).x=m.old w) ∧
  (∀ x, added v.b m w x=due b c x) ∧ v.q.trace.goal w=g+b ∧ coefs (f w)=a+c

omit [Fintype I] in
/--
id: F6365
from: [I0800, F6246, F6340, F6363, F6364]
keywords: [paid, merged signed scalar, coefficient addition, authentic opening]

Given the base physical bill and the specified increment,
the reader can add both before the original signed check.
-/
theorem paid (h : merged m v f w) : Q4Revised.paid v m f w := by
  obtain ⟨p,g,a,b,c,t,u,h,j⟩ := h
  intro l
  rw [Q4Physical.charge,h,j,Q4Linear.append,split _ _ _ p,← t l,u,due,due]
  ring

/--
id: F6366
from: [I0778, I0800, F6342, F6363, F6365]
keywords: [separate domain, recoded counts, physical charge, one application, ideal tape]

Only the unchanged producer bill has to be priced in addition to
the unique array in F6363. The extra tests use the existing three
scalar openings. This says nothing about the deployed transcript.
-/
theorem cost [Fintype Ω] {P S : Ω → Prop} (r : Q4Revised.Setup v m P)
    (ok : ∀ w, S w → Q4Revised.Input v m f P w ∧ merged m v f w) :
    Cost (Q E) 3119056981 S (Q4End.Conclusion v) :=
  Q4Revised.cost v m f r fun w h => ⟨(ok w h).1,paid m w v f (ok w h).2⟩

end
end Akita.Q4Upgrade
