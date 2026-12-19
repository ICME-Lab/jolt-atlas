import Akita.Q4Expansion

/-! I0814. A label is reserved after it has appeared as the
output of a digest query or as one selected missing preimage.
Ordinary repeated digest queries use the original record. -/
namespace Akita.Q4Exposure
open Q4Digest Q4Expansion
open scoped Classical
noncomputable section

structure State (B D : Type) where
  index : Index B D
  marked : Finset (Ticket D)
  privateKey : ∀ k, k ∉ marked → Missing index k

variable {B D : Type} (a b c : State B D) (k : Ticket D)
def empty (B D : Type) : State B D := ⟨fun _ _ _ => none,∅,fun _ _ => rfl⟩
structure Later : Prop where
  index : Extends a.index b.index
  mark : a.marked ⊆ b.marked
  hold : ∀ j ∈ a.marked, Missing a.index j → Missing b.index j

/--
id: F6759
from: [I0814, F6752, F6753]
keywords: [digest table, sticky prediction, history extension]

Arbitrary numbers of ordinary queries and digest insertions
may separate reservation of a missing preimage and verification.
-/
theorem chain (r : Later a b) (s : Later b c) : Later a c :=
  ⟨fun _ _ _ _ h => s.index _ _ _ _ (r.index _ _ _ _ h),r.mark.trans s.mark,
    fun j m h => s.hold j (r.mark m) (r.hold j m h)⟩

def reserve : State B D where
  index := a.index
  marked := insert k a.marked
  privateKey _ h := a.privateKey _ fun m => h (Finset.mem_insert_of_mem m)

/--
id: F6760
from: [I0814, F6759]
keywords: [single reservation, unchanged table, one query]

Reservation has no effect on the actual oracle or the
partial expansions.
-/
theorem reserved : Later a (reserve a k) ∧ k ∈ (reserve a k).marked :=
  ⟨⟨fun _ _ _ _ h => h,fun _ h => Finset.mem_insert_of_mem h,fun _ _ h => h⟩,
    Finset.mem_insert_self ..⟩

abbrev Data (B : Type) (j : Ticket D) := Packed B D j.2.1
def get (j : Ticket D) : Option (Data B j) := a.index j.1 j.2.1 j.2.2
variable (x : Data B k)
def put : Index B D :=
  fun i s d => Function.update (get a) k (some x) (i,s,d)

def add : State B D where
  index := put a k x
  marked := insert k a.marked
  privateKey j e := by
    have q := mt Finset.mem_insert.mpr e
    have ne : j≠k := fun h => q (.inl h)
    change Function.update (get a) k (some x) j=none
    rw [Function.update_of_ne ne]
    exact a.privateKey j fun m => q (.inr m)

/--
id: F6761
from: [I0814, F6759, F6760]
keywords: [fresh answer, table insertion, single ticket, no prediction hit]

Putting a fresh value outside the reserved set protects
all unresolved predictions at once.
-/
theorem inserted (f : k ∉ a.marked) :
    Later a (add a k x) ∧ get (add a k x) k=some x := by
  refine ⟨⟨?_,fun _ m => Finset.mem_insert_of_mem m,?_⟩,Function.update_self ..⟩
  · intro i s d u h
    have ne : (i,s,d)≠k := by
      rintro rfl
      have v : a.index i s d=none := a.privateKey _ f
      rw [v] at h
      contradiction
    change Function.update (get a) k (some x) (i,s,d)=some u
    rw [Function.update_of_ne ne]
    exact h
  intro j m h
  have ne : j≠k := fun e => f (e ▸ m)
  change Function.update (get a) k (some x) j=none
  rw [Function.update_of_ne ne]
  exact h

variable (h : Q4Digest.Hash B D)

/--
id: F6762
from: [I0814, F6755, F6761]
keywords: [recorded preimage, typed oracle answer, dictionary integrity]

Every successful insertion of an actual oracle answer
preserves recompression correctness.
-/
theorem valid (v : Correct a.index h) (e : h k.1 k.2.1 x=k.2.2) :
    Correct (add a k x).index h := by
  intro i s d y g
  change Function.update (get a) k (some x) (i,s,d)=some y at g
  by_cases q : (i,s,d)=k
  · subst k
    rw [Function.update_self] at g
    rw [← Option.some.inj g]
    exact e
  rw [Function.update_of_ne q] at g
  exact v i s d y g

def query (s : Shape) (u : Packed B D s) :=
  match expand a.index s u with
  | .ok _ => a
  | .error d => reserve a d

/--
id: F6763
from: [I0814, F6753, F6758, F6759, F6760, F6761]
keywords: [verified proof, earlier query, forwarded key, entire message]

Under these table transitions, every challenge query reaching
a verified proof had its final expansion at first exposure.
-/
theorem forwarded (s : Shape) (u : Body B s)
    (r : Recovered b.index h s u) (l : Later (query a s (compress h s u)) b) :
    expand a.index s (compress h s u)=.ok u := by
  have f : Extends a.index b.index := by
    unfold query at l
    split at l <;> exact l.index
  rcases first b.index h f s u r with eq|⟨d,e,t,n⟩
  · exact eq
  rw [query,e] at l
  exact (n (l.hold d (reserved a d).2 t)).elim

end
end Akita.Q4Exposure
