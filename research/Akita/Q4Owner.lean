import Akita.Q4Sized

/-! I0815. Support of a changed table in Appendix E.
Project all descendants onto their first key at a chosen
checkpoint, or all coordinates onto their common fold key. -/
namespace Akita.Q4Owner
open Finset
open scoped Classical
noncomputable section

inductive Machine (A R : Type)
  | stop
  | read (a : A) (f : R → Machine A R)

variable {A R I U : Type}
def visited : Machine A R → (A → R) → Finset A
  | .stop,_ => ∅
  | .read a f,x => insert a (visited (f (x a)) x)

variable (m : Machine A R) (x : A → R) (owner : A → Option I)
def touches (i : I) := ∃ a ∈ visited m x, owner a=some i

/--
id: F6798
from: [I0815, F6782, E05787]
keywords: [subtree, adaptive order, first query, changed table, checkpoint support]

If a different table visits a region, the original one
visits it too whenever only that region has changed.
-/
theorem original {y : A → R} (i : I)
    (same : ∀ a, owner a≠some i → x a=y a)
    (hit : touches m y owner i) : touches m x owner i := by
  induction m with
  | stop =>
    obtain ⟨a,h,_⟩ := hit
    exact (notMem_empty _ h).elim
  | read a f ih =>
    by_cases e : owner a=some i
    · exact ⟨a,mem_insert_self ..,e⟩
    obtain ⟨b,h,z⟩ := hit
    have r : b≠a := fun t => e (t ▸ z)
    have v : touches (f (x a)) y owner i := by
      rw [same a e]
      exact ⟨b,(mem_insert.mp h).resolve_left r,z⟩
    obtain ⟨c,t,u⟩ := ih _ v
    exact ⟨c,mem_insert_of_mem t,u⟩

/-- Calls in the author phase, then at most one additional
owner for the verification path. An irrelevant call can be
assigned to none. -/
structure Plan (budget : ℕ) (U : Type) where
  calls : Finset U
  cap : calls.card≤budget
  covers : U → Option I
  last : Option I
  charged : ∀ i, touches m x owner i →
    (∃ u ∈ calls, covers u=some i) ∨ last=some i

variable {W : ℕ} (p : Plan m x owner W U)
include p

/--
id: F6799
from: [I0815, F6798]
keywords: [key support, fold probe, verifier path, subtree, expected cost]

For the fixed table, at most W+1 region indices admit a
relevant successful continuation by changing their own cells.
An author call can visit many cells of that region.
-/
theorem count (s : Finset I) (h : ∀ i ∈ s, ∃ y,
    (∀ a, owner a≠some i → x a=y a) ∧ touches m y owner i) :
    s.card≤W+1 := by
  have sub : s.image some ⊆ insert p.last (p.calls.image p.covers) := by
    intro z hz
    obtain ⟨i,hi,rfl⟩ := mem_image.mp hz
    obtain ⟨y,f,r⟩ := h i hi
    rcases p.charged i (original m x owner _ f r) with u|u
    · exact mem_insert_of_mem (mem_image.mpr u)
    · rw [u]
      exact mem_insert_self ..
  have q := card_le_card sub
  rw [card_image_of_injective _ (show Function.Injective (@some I) from fun _ _ => Option.some.inj)] at q
  exact q.trans ((card_insert_le ..).trans
    (Nat.add_le_add_right (card_image_le.trans p.cap) 1))

/--
id: F6800
from: [I0815, F6798, F6799]
keywords: [indexed extraction, one coordinate, fork support, distinct logical keys]

A coordinate-specific support also lies in this projection.
Only the one changed coordinate at the given key need vary.
-/
theorem coordinate (s : Finset I) (atKey : I → A)
    (own : ∀ i, owner (atKey i)=some i)
    (h : ∀ i ∈ s, ∃ y, (∀ a, a≠atKey i → x a=y a) ∧ atKey i ∈ visited m y) :
    s.card≤W+1 := by
  apply count m x owner p s
  intro i hi
  obtain ⟨y,e,f⟩ := h i hi
  exact ⟨y,fun a n => e a fun u => n (u.symm ▸ own i),atKey i,f,own i⟩

end
end Akita.Q4Owner
