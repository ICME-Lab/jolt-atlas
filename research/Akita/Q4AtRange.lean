import Akita.Q4AfterColumn
import Akita.Q4First

/-! I0807. At the first checkpoint the three branches use
the same two word walks. Count recovery needs no word success. -/
namespace Akita.Q4AtRange
open Q4Field Q4Question Q4Nine Q4Log Q4Ranges Q4Bags Suffix
open scoped Q4Field
noncomputable section
variable {Ω : Type*} (v : Trial Ω) (t : Tape Ω) (w : Ω) (b : Book)

def Words := ∀ i, ∃ s : V E 0,
  Q4ProductWalk.Path b (words v w) 0 (v.d.word i) s (v.p w i)
    (t.u i).index ((t.u i).x w) ((t.u i).line w)

/--
id: F6537
from: [I0807, F6522]
keywords: [two word products, range endpoint, one transcript]

Restore the word roots on any branch which returns their two equations.
-/
theorem readWords (r : Words v t w b) (safe : Safe b)
    (h : ∀ i, diff (t.u i) (words v) w=0) : ∀ i, trueWord v i w := by
  intro i
  obtain ⟨_,p⟩ := r i
  exact Q4ProductWalk.words p safe (sub_eq_zero.mp (h i))

structure Original : Prop where
  guarded : ∃ u, Q4Bridge.original (b:=b) u (v.z w) (v.r.get w)
  word : Words v t w b
  count : ∀ i, Q4ProductWalk.Count b (bins v w) (v.d.count i) (v.u w i)
    (t.c i).index ((t.c i).x w) ((t.c i).line w)
  tag : Seen b 1 ((0:E)=0 ∧ errors v t w=0)
    (fun a => 0+AffineBatch.form (errors v t w) a=0) (t.x.get w)

/--
id: F6538
from: [I0807, F5999, F6510, F6523, F6531, F6537]
keywords: [original protocol, four product roots, guarded range, tag recovery]

All four endpoint equations follow from the first common residual.
-/
theorem original (r : Original v t w b) (safe : Safe b)
    (e : equations v w) (h : residual v t w=0) : Q4Words.valid (v.z w) := by
  have a := (safe.tags r.tag ((zero_add _).trans h)).2
  obtain ⟨u,q⟩ := r.guarded
  apply Q4Bridge.words u _ _ safe q
  apply early _ _ _ _ _ e
  · apply readWords v t w b r.word safe
    intro i
    cases i
    · exact neg_eq_zero.mp (congrFun a 2)
    · exact neg_eq_zero.mp (congrFun a 3)
  · intro i
    apply (r.count i).sound safe
    apply sub_eq_zero.mp
    cases i
    · exact congrFun a 0
    · exact congrFun a 1

variable (x : V E 2)
structure Revised : Prop where
  guarded : ∃ u, Q4Bridge.revised (b:=b) u (v.z w) (v.r.get w)
  word : Q4First.condition v w → Words v t w b
  count : ∀ i, Q4ProductWalk.Count b (Q4First.factors v w) (Q4Inventory.bins i) (v.u w i)
    (t.c i).index ((t.c i).x w) ((t.c i).line w)
  tag : Q4First.condition v w → Seen b 1 ((0:E)=0 ∧ Q4First.err v t w=0)
    (fun a => 0+AffineBatch.form (Q4First.err v t w) a=0) x

/--
id: F6539
from: [I0807, F6324, F6510, F6523, F6532, F6537]
keywords: [revised protocol, conditional words, unconditional counts, guarded range]

Digit endpoints arrive from the next checkpoint, irrespective of
the meaning of word labels. Only a good count table needs a word test.
-/
theorem revised (r : Revised v t w b x) (safe : Safe b)
    (e : Q4First.equations v w) (c : ∀ i, Q4First.digit v t w i=0)
    (h : Q4First.condition v w → AffineBatch.form (Q4First.err v t w) x=0) :
    Q4OneDraw.exactCounts (v.z w) := by
  obtain ⟨u,q⟩ := r.guarded
  apply Q4Bridge.counts u _ _ safe q
  apply Q4Receipt.restore _ _ _ v.d _ e
  · exact fun i => (r.count i).sound safe (sub_eq_zero.mp (c i))
  · intro g
    have a := (safe.tags (r.tag g) ((zero_add _).trans (h g))).2
    apply readWords v t w b (r.word g) safe
    intro i
    cases i
    · exact neg_eq_zero.mp (congrFun a 0)
    · exact neg_eq_zero.mp (congrFun a 1)

end
end Akita.Q4AtRange
