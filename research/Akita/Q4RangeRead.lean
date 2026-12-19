import Akita.Q4RangeFlow

/-! I0820. Read the first four paths into the existing cut equations.
Attachment uses only the static order, the header and field values. -/
namespace Akita.Q4RangeRead
open Q4Field Q4Question Q4Program Q4Words Q4RangeFlow Q4ForestCost Q4Nine
  Q4Interval Q4Log Q4Bags EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} {W : Type} {b : Book} {w : W} {n : ℕ}
  {s : W → Source} {o : Header} {y : Out n}
  {v : Trial Ω} {t : Q4Ranges.Tape Ω} {a : Ω}

structure Fields (v : Trial Ω) (t : Q4Ranges.Tape Ω) (a : Ω)
    (s : Source) (o : Header) (y : Out n) : Prop where
  order : v.d=Q4Forest.layout
  src : v.z a=s
  ones : s.ones=o
  poles : v.r.get a=y.r
  word : v.p a=y.z.1
  count : v.u a=y.z.2
  wi : ∀ i, (t.u i).index=Q4Inventory.address i ∘ nat
  ci : ∀ i, (t.c i).index=Q4Inventory.label i ∘ nat
  wx : ∀ i, (t.u i).x a=(y.a i).x
  cx : ∀ i, (t.c i).x a=Q4ForestCost.cx y.c i
  wl : ∀ i, (t.u i).line a=(y.a i).line
  cl : ∀ i, (t.c i).line a=(y.c i).line

/--
id: F6906
from: [I0820, F6537, F6895, F6904]
keywords: [word endpoints, both modes, arithmetic difference, signed payment]

Reading the fields yields both paths and the two actual differences.
-/
theorem words {d : Spec n} (r : Gives b w (run d s o) y)
    (f : Fields v t a (s w) o y) :
    Q4AtRange.Words v t a b ∧ ∀ i,
      diff (t.u i) (Q4Ranges.words v) a=wordErr (s w) y.r y.a i := by
  have h := path r
  constructor
  · intro i
    refine ⟨0,?_⟩
    rw [Q4Ranges.words,f.order,f.src,f.poles,f.word,f.wi,f.wx,f.wl]
    exact h.word i
  intro i
  rw [diff,Q4Ranges.words,f.src,f.poles,f.wl,f.wi,f.wx]
  rfl

/--
id: F6907
from: [I0820, F6538, F6896, F6904, F6906]
keywords: [early range, original products, public field attachment, chronological reduction]

The legacy mode supplies the original range stage and the actual
top equations. The statement holds before proving any word bound.
-/
theorem original {y : Out 4} (r : Gives b w (run legacy s o) y)
    (f : Fields v t a (s w) o y) (u : t.x.get a=y.tag) :
    Q4AtRange.Original v t a b ∧ Q4Ranges.equations v a := by
  have h := path r
  have e := words r f
  have k (i : Bool) : diff (t.c i) (Q4Ranges.bins v) a=binErr (s w) y.r y.c i := by
    rw [diff,Q4Ranges.bins,f.src,f.poles,f.cl,f.ci,f.cx]
    rfl
  refine ⟨⟨?_,e.1,?_,?_⟩,?_⟩
  · rw [f.src,f.poles]
    exact h.guard
  · intro i
    rw [Q4Ranges.bins,f.order,f.src,f.poles,f.count,f.ci,f.cx,f.cl]
    exact h.count i
  · simpa only [Q4Ranges.errors,k,e.2,u] using h.tag
  rw [Q4Ranges.equations,Q4Bags.checked,f.order,f.src,f.ones,f.poles,f.word,f.count]
  exact h.checked

/--
id: F6908
from: [I0820, F6539, F6896, F6904, F6906]
keywords: [recoded range, unconditional count paths, public field attachment, two early tags]

Both recoded count endpoints are available even when the word
conclusion will be unused. No label assertion enters this result.
-/
theorem revised {y : Out 2} (r : Gives b w (run changed s o) y)
    (f : Fields v t a (s w) o y) :
    Q4AtRange.Revised v t a b y.tag ∧ Q4First.equations v a := by
  have h := path r
  have e := words r f
  refine ⟨⟨?_,fun _ => e.1,?_,fun _ => ?_⟩,?_⟩
  · rw [f.src,f.poles]
    exact h.guard
  · intro i
    rw [Q4First.factors,f.src,f.poles,f.count,f.ci,f.cx,f.cl]
    exact h.count i
  · simpa only [Q4First.err,e.2] using h.tag
  rw [Q4First.equations,Q4Receipt.checked,f.src,f.ones,f.poles,f.word,f.count]
  exact h.checked

end
end Akita.Q4RangeRead
