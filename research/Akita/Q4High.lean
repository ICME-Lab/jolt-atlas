import Akita.Q4Patch

/-! I0795. Two high-point tests, on a single draw preceding the
session binding. The trace query has no additional coordinates. -/
namespace Akita.Q4High
open Q4Field Q4Tape EntryPrices RowCheck Suffix Finset
open scoped Q4Field Classical
noncomputable section

structure Query (m n : ℕ) where
  src : Row n → Row m → Base
  low : V E m
  values : Row n → E

variable {m n : ℕ} (q : Query m n)
def src (i : Row (m+n)) :=
  let t := (Fin.appendEquiv m n).symm i
  inc (q.src t.2 t.1)
def trueLow (j : Row n) := project (inc ∘ q.src j) q.low
def err (j : Row n) := q.values j-trueLow q j
def openAt (x : V E n) :=
  project q.values x=project (src q) (Fin.append q.low x)

/--
id: F6220
from: [I0795, F1484, F6160, O0418]
keywords: [low projection, high fold, same source, binary index]

Equality of the two submitted scalars amounts to testing the
entire low vector discrepancy at the fresh high point.
-/
theorem equal (x : V E n) : openAt q x ↔ project (err q) x=0 := by
  rw [openAt,EntryPrices.split]
  have e (j : Row n) : (fun i => src q (Fin.append i j))=inc ∘ q.src j := by
    funext i
    change inc (q.src ((Fin.appendEquiv m n).symm (Fin.appendEquiv m n (i,j))).2
      ((Fin.appendEquiv m n).symm (Fin.appendEquiv m n (i,j))).1)=_
    rw [Equiv.symm_apply_apply]
    rfl
  have ev (i j) : src q (Fin.append i j)=(inc ∘ q.src j) i := congrFun (e j) i
  simp only [ev,err,trueLow,project,sub_mul,sum_sub_distrib,sub_eq_zero]

/--
id: F6221
from: [I0795, F1487, F6220]
keywords: [wrong low vector, genuine scalar, arbitrary fixed point, entry]

The low points and both arrays need only be fixed before the
high draw. They can depend on the earlier interactive history.
-/
theorem entry (bad : q.values≠trueLow q) :
    bound (Q E) n (univ.filter (openAt q)) := by
  classical
  obtain ⟨i,ne⟩ := Function.ne_iff.mp bad
  exact oneBlock (err q) i (sub_ne_zero.mpr ne) (Equiv.refl _) _
    fun _ h => (equal q _).mp (mem_filter.mp h).2

abbrev Hist := Query 18 8
abbrev Model := Query 30 2
abbrev Split := V E 8 × V E 2

/--
id: F6222
from: [I0795, F5914, F6221]
keywords: [eight plus two, joint high draw, fixed vector, projection error, maximum]

At most eight units are needed if either vector is wrong.
There is no requirement that both vectors be wrong.
-/
theorem joint (h : Hist) (w : Model)
    (bad : ¬ (h.values=trueLow h ∧ w.values=trueLow w))
    (s : Finset Split) (ok : ∀ x ∈ s, openAt h x.1 ∧ openAt w x.2) :
    bound (Q E) 8 s := by
  classical
  by_cases first : h.values=trueLow h
  · have v := entry w (fun e => bad ⟨first,e⟩)
    apply Entry.weaker (i:=2) _ (by decide)
    apply Entry.sections
    intro i
    have sub : sectionAt s i ⊆ univ.filter (openAt w) := fun j t =>
      mem_filter.mpr ⟨mem_univ _,(ok (i,j) (mem_filter.mp t).2).2⟩
    exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans v
  have sub : s ⊆ univ.filter (openAt h) ×ˢ univ := fun t ht =>
    mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _,(ok t ht).1⟩,mem_univ _⟩
  apply (Nat.mul_le_mul_right _ (card_le_card sub)).trans
  rw [card_product,card_univ,Fintype.card_prod,mul_right_comm,← mul_assoc 8]
  exact Nat.mul_le_mul_right _ (entry h first)

variable {Ω : Type*} [Fintype Ω] {P : Ω → Prop}

/--
id: F6223
from: [I0795, F5891, F6222, E05615]
keywords: [scalar openings, two arrays, shared ideal response, submitted values]

The bound applies on all histories with genuine scalar checks
and fixed candidates, without conditioning on native acceptance.
-/
theorem cost (x : Draw Ω Split) (h : Ω → Hist) (m : Ω → Model)
    (fh : Fixed x h) (fm : Fixed x m)
    (ok : ∀ w, P w → openAt (h w) (x.get w).1 ∧ openAt (m w) (x.get w).2) :
    Cost (Q E) 8 P (fun w => (h w).values=trueLow (h w) ∧ (m w).values=trueLow (m w)) := by
  apply exchange x
  intro w s hit
  by_cases wrong : ¬((h w).values=trueLow (h w) ∧ (m w).values=trueLow (m w))
  · apply joint _ _ wrong
    intro a ha
    have z := ok _ (hit a ha).1
    rwa [fh,fm,x.read] at z
  have empty : s=∅ := by
    apply eq_empty_of_forall_notMem
    intro a ha
    apply (hit a ha).2
    rw [fh,fm]
    exact not_not.mp wrong
  simp [bound,empty]

end
end Akita.Q4High
