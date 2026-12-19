import Akita.Q4Log

/-! I0793. Recover the four signed differences, price the first
disputed descent, and then apply the monic multiset argument. -/
namespace Akita.Q4Ranges
open Q4Field Q4Words Q4Tape Q4Nine Q4Bags Q4Select Q4Log Suffix Finset
open scoped Q4Field Classical
noncomputable section
variable {Ω : Type*}

def width (i : Bool) := if i then 20 else 16
structure Tape (Ω : Type*) where
  x : Draw Ω (V E 4)
  u : Bool → End Ω Site E 30
  c : (i : Bool) → End Ω Bin E (width i+6)

variable (b : Trial Ω) (t : Tape Ω)
def words (w : Ω) := factor (b.z w) (b.r.get w)
def bins (w : Ω) := gate (b.z w) (b.r.get w)
def errors (w : Ω) : V E 4 :=
  ![diff (t.c false) (bins b) w, diff (t.c true) (bins b) w,
    -diff (t.u false) (words b) w, -diff (t.u true) (words b) w]
def residual (w : Ω) := AffineBatch.form (errors b t w) (t.x.get w)
def trueWord (i : Bool) (w : Ω) := wordOK b.d (b.z w) (b.r.get w) (b.p w) i
def trueCount (i : Bool) (w : Ω) := countOK b.d (b.z w) (b.r.get w) (b.u w) i
def roots : Fin 4 → Ω → Prop :=
  ![trueWord b false,trueWord b true,trueCount b false,trueCount b true]
def equations (w : Ω) := checked b.d (b.z w) (b.r.get w) (b.p w) (b.u w)
def wi (i : Bool) : Fin 4 := if i then 1 else 0
def ci (i : Bool) : Fin 4 := if i then 3 else 2

variable (P : Ω → Prop)

def Word (i : Bool) := ∃ s : Cut (roots b) (wi i) → V E 0,
    Trace (onCut (roots b) (wi i) P) (words b ∘ Subtype.val) 29 0 (b.d.word i) s
      (fun w => b.p w.val i) ((t.u i).pull Subtype.val)
def Count (i : Bool) := ∃ x : Draw (Cut (roots b) (ci i)) (V E 5),
    Fixed x (bins b ∘ Subtype.val) ∧ Fixed x (fun w => b.u w.val i) ∧
    Trace (onCut (roots b) (ci i) P) (bins b ∘ Subtype.val) (width i) 5 (b.d.count i)
      x.get (fun w => Q4Siblings.read (b.u w.val i) (x.get w)) ((t.c i).pull Subtype.val)

structure Ready : Prop where
  before : Fixed t.x (errors b t)
  word : ∀ i, Word b t P i
  count : ∀ i, Count b t P i

variable {P} [Fintype Ω] {S : Ω → Prop}

/--
id: F6186
from: [I0793, F5989, F6184, F5911]
keywords: [first word descent, negative discrepancy, last line, lower and upper]

The tag indices 2 and 3 cover the first and second word
products. Both have the negative line sign.
-/
theorem word (i : Bool) (r : Word b t P i) (h : ∀ w, S w → P w ∧ errors b t w=0) :
    Cost (Q E) 871 (onCut (roots b) (wi i) S) (onCut (roots b) (wi i) (trueWord b i)) := by
  obtain ⟨s,u⟩ := r
  apply Q4Path.words (k:=29) (a:=b.d.word i) (e:=words b ∘ Subtype.val)
    (s:=s) (u:=fun w => b.p w.val i)
  apply path u
  intro w a
  obtain ⟨p,g⟩ := h w.val a
  refine ⟨p,?_⟩
  change diff (t.u i) (words b) w.val=0
  cases i
  · exact neg_eq_zero.mp (congrFun g 2)
  · exact neg_eq_zero.mp (congrFun g 3)

/--
id: F6187
from: [I0793, F5992, F6184, F5912]
keywords: [count packet, first false claim, 64 roots, narrow, wide]

Both split-root checks are included. Their residuals have
indices 0 and 1, in positive line orientation.
-/
theorem count (i : Bool) (r : Count b t P i) (h : ∀ w, S w → P w ∧ errors b t w=0) :
    Cost (Q E) 871 (onCut (roots b) (ci i) S) (onCut (roots b) (ci i) (trueCount b i)) := by
  obtain ⟨x,q,v,u⟩ := r
  apply raiseCost (Q4Split.count (k:=width i) x (b.d.count i) _ _ q v _) (by cases i <;> decide)
  apply path u
  intro w a
  obtain ⟨p,g⟩ := h w.val a
  refine ⟨p,?_⟩
  change diff (t.c i) (bins b) w.val=0
  cases i
  · exact congrFun g 0
  · exact congrFun g 1

/--
id: F6188
from: [I0793, F5911, F5999, F6186, F6187]
keywords: [four trees, range, earlier cap, two monic equations]

All products in the two reader comparisons refer to one early
source. The first disputed index was fixed before its descent.
-/
theorem forest (r : Ready b t P) (h : ∀ w, S w → P w ∧ errors b t w=0 ∧ equations b w) :
    Cost (Q E) 871 S (fun w => passes (b.z w) (b.r.get w)) := by
  have k : ∀ w, S w → P w ∧ errors b t w=0 := fun w g => ⟨(h w g).1,(h w g).2.1⟩
  have cost : Cost (Q E) 871 S (fun w => ∀ i, roots b i w) := by
    apply maximum
    intro i
    fin_cases i
    · exact word b t false (r.word _) k
    · exact word b t true (r.word _) k
    · exact count b t false (r.count _) k
    · exact count b t true (r.count _) k
  apply cost.map
  intro w q bad
  refine ⟨q,fun f => bad (early _ _ _ _ _ (h w q).2.2 ?_ ?_)⟩
  · rintro (_|_)
    · exact f 0
    · exact f 1
  · rintro (_|_)
    · exact f 2
    · exact f 3

/--
id: F6189
from: [I0793, F6056, F6188, F5924]
keywords: [range accumulator, fixed source, one tag draw, 871, monic membership]

Explicitly price the four leaf tags before the forest and
the early test, at the cut after the implicit product.
-/
theorem cost (r : Ready b t P)
    (h : ∀ w, S w → P w ∧ residual b t w=0 ∧ equations b w) :
    Cost (Q E) 2147484520 S (fun w => valid (b.z w)) := by
  have a : Cost (Q E) 1 S (fun w => S w ∧ errors b t w=0) := by
    apply (Q4Merge.tags t.x (fun _ => 0) (errors b t) (fun _ _ => rfl) r.before).map
    intro w s n
    exact ⟨by rw [zero_add]; exact (h w s).2.1,fun v => n ⟨s,v.2⟩⟩
  have c : Early (fun w => passes (b.z w) (b.r.get w)) (fun w => valid (b.z w)) := by
    refine ⟨b.r,fun w => ⟨b.z w,fun v => ⟨?_,?_⟩⟩⟩
    · intro g
      rwa [b.fixed,b.r.read] at g
    · intro g
      rwa [b.fixed]
  exact (a.chain (forest b t r fun w g => ⟨(h w g.1).1,g.2,(h w g.1).2.2⟩)).chain c.cost

end
end Akita.Q4Ranges
