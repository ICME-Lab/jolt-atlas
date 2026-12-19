import Akita.Q4Receipt

/-! I0799. The conditional first-dispute rule. The meaning of a
word dispute depends only on the fixed source and posted roots. -/
namespace Akita.Q4First
open Q4Tape Q4Nine Q4Field Q4Checksums Q4Log Q4Select Q4Ranges
  Q4Inventory Suffix
open scoped Q4Field Classical
noncomputable section
variable {Ω : Type*} (b : Trial Ω) (t : Q4Ranges.Tape Ω)

def factors (w : Ω) := Q4NewLeaf.leaf (b.z w) (b.r.get w)
def countRoot (i : Bool) (w : Ω) :=
  Q4NewLeaf.genuine (b.z w) (b.r.get w) (b.u w) i
def wordRoot (i : Bool) (w : Ω) := good (b.z w) → trueWord b i w
def root : Fin 4 → Ω → Prop :=
  ![wordRoot b false,wordRoot b true,countRoot b false,countRoot b true]
def equations (w : Ω) := Q4Receipt.checked (b.u w) (b.z w) (b.r.get w) (b.p w)
def condition (w : Ω) := good (b.z w)
def digit (w : Ω) (i : Bool) := diff (t.c i) (factors b) w
def err (w : Ω) : V E 2 :=
  ![-diff (t.u false) (Q4Ranges.words b) w,-diff (t.u true) (Q4Ranges.words b) w]
def claims (w : Ω) :=
  (∀ i, digit b t w i=0) ∧ (condition b w → err b t w=0)

variable (P : Ω → Prop)
def Word (i : Bool) := ∃ s : Cut (root b) (wi i) → V E 0,
    Trace (onCut (root b) (wi i) P) (Q4Ranges.words b ∘ Subtype.val) 29 0 (b.d.word i) s
      (fun w => b.p w.val i) ((t.u i).pull Subtype.val)
def Count (i : Bool) := ∃ x : Draw (Cut (root b) (ci i)) (V E 5),
    Fixed x (factors b ∘ Subtype.val) ∧ Fixed x (fun w => b.u w.val i) ∧
    Trace (onCut (root b) (ci i) P) (factors b ∘ Subtype.val) (width i) 5 (Q4Inventory.bins i)
      x.get (fun w => Q4Siblings.read (b.u w.val i) (x.get w)) ((t.c i).pull Subtype.val)
structure Ready : Prop where
  word : ∀ i, Word b t P i
  count : ∀ i, Count b t P i

variable {P} [Fintype Ω] {S : Ω → Prop}

/--
id: F6326
from: [I0799, F5910, F6184, F6186, F6316]
keywords: [conditional root, first fault, word descent, early source]

A selected bad word root implies the counts are good. A leaf
claim conditional on that property therefore suffices on its cut.
-/
theorem word (i : Bool) (r : Word b t P i) (ok : ∀ w, S w → P w ∧ claims b t w) :
    Cost (Q E) 871 (onCut (root b) (wi i) S) (onCut (root b) (wi i) (wordRoot b i)) := by
  obtain ⟨s,u⟩ := r
  have g (w : Cut (root b) (wi i)) : condition b w.val := by
    have h := ((selected _ _ _).mp w.property).1
    have e : root b (wi i)=wordRoot b i := by cases i <;> rfl
    rw [e] at h
    exact Classical.byContradiction fun v => h (fun p => (v p).elim)
  have h : Cost (Q E) 871 (onCut (root b) (wi i) S) (onCut (root b) (wi i) (trueWord b i)) := by
    apply Q4Path.words (k:=29) (a:=b.d.word i) (e:=Q4Ranges.words b ∘ Subtype.val)
      (s:=s) (u:=fun w => b.p w.val i)
    apply path u
    intro w a
    obtain ⟨p,_,q⟩ := ok w.val a
    have e := q (g w)
    refine ⟨p,?_⟩
    change diff (t.u i) (Q4Ranges.words b) w.val=0
    cases i
    · exact neg_eq_zero.mp (congrFun e 0)
    exact neg_eq_zero.mp (congrFun e 1)
  exact h.map fun _ p bad => ⟨p,fun v => bad fun _ => v⟩

/--
id: F6327
from: [I0799, F5992, F6184, F6187, F6318]
keywords: [count descent, first disputed root, late tags, independent dictionary]

On the count cuts both leaf claims are unconditionally available.
The split-root packet starts with the same five free coordinates.
-/
theorem count (i : Bool) (r : Count b t P i) (ok : ∀ w, S w → P w ∧ claims b t w) :
    Cost (Q E) 871 (onCut (root b) (ci i) S) (onCut (root b) (ci i) (countRoot b i)) := by
  obtain ⟨x,q,v,u⟩ := r
  apply raiseCost (Q4Split.count (k:=width i) x (Q4Inventory.bins i) _ _ q v _) (by cases i <;> decide)
  apply path u
  intro w a
  exact ⟨(ok _ a).1,(ok _ a).2.1 i⟩

/--
id: F6328
from: [I0799, F5911, F6324, F6326, F6327]
keywords: [four trees, conditional word terms, unconditional count terms, common cap]

All four descents together still cost at most 871. A successful
history need not assert anything about the words on a bad count
table. No new conditional distribution is used.
-/
theorem receipt (r : Ready b t P)
    (ok : ∀ w, S w → P w ∧ claims b t w ∧ equations b w) :
    Cost (Q E) 871 S (fun w => Q4OneDraw.receipt (b.z w) (b.r.get w)) := by
  have k : ∀ w, S w → P w ∧ claims b t w := fun w h => ⟨(ok w h).1,(ok w h).2.1⟩
  have h : Cost (Q E) 871 S (fun w => ∀ i, root b i w) := by
    apply maximum
    intro i
    fin_cases i
    · exact word b t false (r.word _) k
    · exact word b t true (r.word _) k
    · exact count b t false (r.count _) k
    exact count b t true (r.count _) k
  apply h.map
  intro w p bad
  refine ⟨p,fun v => bad (Q4Receipt.restore _ _ _ b.d _ (ok w p).2.2 ?_ ?_)⟩
  · intro q
    cases q
    · exact v 2
    exact v 3
  intro a q
  cases q
  · exact v 0 a
  exact v 1 a

/--
id: F6329
from: [I0799, F6317, F6328]
keywords: [joint early price, renamed gates, exact bits, fixed word table]

The original guarded pair and all word and count descents reach
the new formal histogram.
-/
theorem cost (r : Ready b t P)
    (ok : ∀ w, S w → P w ∧ claims b t w ∧ equations b w) :
    Cost (Q E) 2147484519 S (fun w => Q4OneDraw.exactCounts (b.z w)) :=
  (receipt b t r ok).chain (Q4OneDraw.cost b.z b.r b.fixed (fun _ g => g))

end
end Akita.Q4First
