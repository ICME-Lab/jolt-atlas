import Akita.Q4Recover

/-! I0798. Completeness and membership at the multiset level.
The new high list need not be sorted or have distinct keys. -/
namespace Akita.Q4Recode
open Q4Field Q4Overflow Q4Words Q4Reserve Q4Recover BitColumns Finset
open scoped Q4Field
noncomputable section

def supported (v : Multiset E) := ∀ x ∈ v, ∃ i, cell i=x

/--
id: F6302
from: [I0798, F5921, F6284]
keywords: [typed support, scaled bag, actual alphabet, compressed counts]

Repetition of the selected keys never adds a new alphabet
element, even when uninterpreted field digits are supplied.
-/
theorem support (s : Source) (j : Finset Col) (w : Col → ℕ) :
    supported (active j allCells cell (bits s) w) := by
  intro x hx
  obtain ⟨i,_,m⟩ := Multiset.mem_sum.mp hx
  obtain ⟨a,_,e⟩ := Multiset.mem_map.mp (Multiset.mem_nsmul.mp m).2
  exact ⟨a,e⟩

/--
id: F6303
from: [I0798, F6010, F6285, F6302]
keywords: [multiset enumeration, typed occurrences, repeated slot]

A list of the specified size suffices to realize any supported
multiset. This includes the empty domain and repeated symbols.
-/
theorem arrange (v : Multiset E) (g : supported v) (a : Finset SlotId)
    (h : v.card=a.card) :
    ∃ f : SlotId → Addr, (∑ i ∈ a, ({cell (f i)} : Multiset E))=v := by
  induction v using Multiset.induction_on generalizing a with
  | empty =>
    have z := card_eq_zero.mp h.symm
    exact ⟨fun _ => .inl 0,by simp [z]⟩
  | @cons x v ih =>
    rw [Multiset.card_cons] at h
    obtain ⟨b,e⟩ := g x (Multiset.mem_cons_self _ _)
    obtain ⟨i,hi⟩ := card_pos.mp (show 0<a.card by omega)
    obtain ⟨f,t⟩ := ih (fun y hy => g y (Multiset.mem_cons_of_mem hy)) (a.erase i)
      (by rw [card_erase_of_mem hi];omega)
    refine ⟨fun u => if u=i then b else f u,?_⟩
    rw [← add_sum_erase _ _ hi]
    simp only [if_true,e]
    have r : (∑ u ∈ a.erase i, ({cell (if u=i then b else f u)} : Multiset E))=v :=
      (sum_congr rfl fun u hu => by rw [if_neg (mem_erase.mp hu).1]).trans t
    rw [r,Multiset.singleton_add]

variable (s : Source)
def list := (live s).val.map fun i => Q4Bucket.key (row s i)
def items := active below allCells cell (bits s) power+chunk • list s
def lower := ∀ j ∈ below, allCells.val.map (bits s j)=advertised allCells.card (s.ones j)
def ready (d : Q4Early.Data) := lower s ∧ binary s ∧ rebuilt s d ∧ bag s=items s

/--
id: F6304
from: [I0798, F5921, F6288, F6299, F6302]
keywords: [range recovery, high list, valid table, all words]

The registered word alphabet is recovered from multiset equality,
even when upper count postings are not individual bit populations.
-/
theorem decode (u : typed s) (h : bag s=items s) : valid s := by
  intro i
  have useWord : code (wide i) (s.word i) ∈ bag s :=
    Multiset.mem_map_of_mem (fun j : Site => code (wide j) (s.word j))
      (mem_val.mpr (Q4Words.layout.2.1 i))
  rw [h,items] at useWord
  generalize chunk=n at useWord
  rcases Multiset.mem_add.mp useWord with a|b
  · obtain ⟨j,e⟩ := support _ _ _ _ a
    exact table _ _ j e.symm
  have leaf := (Multiset.mem_nsmul.mp b).2
  rw [list] at leaf
  obtain ⟨t,_,e⟩ := Multiset.mem_map.mp leaf
  obtain ⟨j,p⟩ := u t
  exact table _ _ j (e.symm.trans p)

/--
id: F6305
from: [I0798, F6285, F6292, F6295, F6300, F6301, F6303]
keywords: [lossless recoding, old counts, new count tree, exact histogram, total mass]

Given the old formal histogram and a bounded dictionary, some
new bit source realizes all new equalities with exactly the old
words and count header. No additional count or address is public.
-/
theorem recode (d : Q4Early.Data) (b : Q4Early.Bounded d) (h : agree s) :
    ∃ z : Source, z.word=s.word ∧ z.ones=s.ones ∧
      (∀ j ∈ below, z.bit j=s.bit j) ∧ ready z d := by
  obtain ⟨n,_,y⟩ := lossless s h
  obtain ⟨v,e⟩ := arrange (chunks s cell) (support s above times)
    (live s) (n.trans (fits s).2.symm)
  let z := store s (payload d v)
  obtain ⟨_,lo,wo,on⟩ := stored s (payload d v)
  have q (j) (hj : j ∈ below) : bits z j=bits s j := by
    funext i
    rw [bits,bits,show z.bit j=s.bit j from lo j hj]
  refine ⟨z,wo,on,lo,?_,(packed s d v).1,reconstruct s d v b,?_⟩
  · intro j hj
    rw [q j hj]
    exact h.1 j (mem_filter.mp hj).1
  have same : active below allCells cell (bits z) power=active below allCells cell (bits s) power := by
    exact sum_congr rfl fun j hj => by rw [q j hj]
  have u : list z=chunks s cell := by
    rw [list,← Q4Cover.bag]
    exact (sum_congr (show live z=live s from rfl) fun i _ => by
      rw [show Q4Bucket.key (row z i)=cell (v i) from (packed s d v).2.2 i]).trans e
  rw [items,same,u]
  exact y

end
end Akita.Q4Recode
