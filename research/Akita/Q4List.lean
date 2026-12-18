import Akita.Q4Merge

/-! I0790. Physical positions, public pages and the global counter
for tied scores. All arrays have a meaning before any draw. -/
namespace Akita.Q4List
open Q4Field Q4Raw Q4State Q4Request Q4Ranking Q4Packing Q4Screen
  Q4Semantics Q4Even Q4Scatter Finset
open scoped Q4Field
noncomputable section

variable {k : ℕ} (a : Candidate k)
def active := univ.filter fun t : Pos =>
  a.r.prompt-1≤t.val ∧ t.val<live a.r
def page (t : Pos) := a.page (t.val+1-a.r.prompt)
def out (t : Pos) := gained a.m.model.gain (h a 72 t.val)
def coarse (t : Pos) : Row := fun i => small a.x (1930+i.val/512) t.val i.val
abbrev Item := (_ : Pos) × Word
def entries : Finset Item := (active a).sigma fun t => (page a t).ids
abbrev Seat := Lane × Pos
def split (n : ℕ) : Seat := (idx (n/1024),idx n)
def seat {I : Type} [DecidableEq I] (u : List I) (i : I) := split (u.idxOf i)

structure Ordered (u : List Item) : Prop where
  unique : u.Nodup
  keys : u.toFinset=entries a
  cap : u.length≤524288

/--
id: F6058
from: [I0790, F5838, F5876]
keywords: [active position, response offset, prompt, last input, full request]

Every target has a valid, active source row which uses precisely
its page. This includes the last target when it is at index 1024.
-/
theorem source (j : ℕ) (hj : j<a.r.response) :
    ∃ t ∈ active a, t.val=a.r.prompt+j-1 ∧ page a t=a.page j := by
  have h₁ := a.r.hp
  have := a.r.fit
  refine ⟨⟨a.r.prompt+j-1,by omega⟩,?_,rfl,?_⟩
  · simp only [active,mem_filter,mem_univ,live,true_and]
    constructor <;> omega
  unfold page
  exact congrArg a.page (by dsimp; omega)

/--
id: F6059
from: [I0790, F6051, E05576]
keywords: [flat counter, shortlist, injective tags, variable length, 19 bits]

Every listed entry has a distinct pair of coordinates in the
512 by 1024 grid. No bound on list length beyond the reader cap
is needed. The order can be any duplicate-free enumeration.
-/
theorem separate {I : Type} [DecidableEq I] {u : List I} {s : Finset I}
    (keys : u.toFinset=s) (cap : u.length≤524288) :
    Set.InjOn (seat u) s := by
  have mem {i : I} (h : i ∈ s) : i ∈ u :=
    by rw [← List.mem_toFinset,keys]; exact h
  have hi {i : I} (h : i ∈ s) : u.idxOf i<524288 :=
    (List.idxOf_lt_length_iff.mpr (mem h)).trans_le cap
  intro i hi' j hj' eq
  apply (List.idxOf_inj (mem hi')).mp
  have b := hi hi'
  have c := hi hj'
  simp only [seat,split,idx,Prod.mk.injEq,Fin.ext_iff] at eq
  omega

def col (t : Pos) (i : Word) := margin (a.m.model.embedding i)
  (page a t).q (page a t).header.step (a.m.model.radius i) (page a t).header.e
  (Q4Screen.score ((page a t).raw ((page a t).ranked (k-1))))
def gap (t : Pos) (i : Word) : Base :=
  (col a t i:Base)+if i ∈ (page a t).ids then 1048576 else 0
def address (t : Pos) (i : Word) := site (3799+i.val/512) t.val i.val
structure Layout (z : Q4Words.Source) : Prop where
  query : ∀ t ∈ active a, (page a t).q=coarse a t
  margin : ∀ t ∈ active a, ∀ i, z.word (address t i)=gap a t i

/--
id: F6060
from: [I0790, F6017, F5924]
keywords: [coarse projection, unlisted token, wide gap, last tile, signed value]

A score outside the list always uses a wide site in the 297 output
planes. The last plane may have only 384 real entries.
-/
theorem read {z : Q4Words.Source} (d : Layout a z) (ln : Linked a.x z)
    (v : Q4Words.valid z) (t : Pos) (ht : t ∈ active a) :
    Words (page a t).q ∧
    ∀ i ∉ (page a t).ids, ∃ x : ℤ, (0≤x ∧ x<2^20) ∧ (col a t i:Base)=x := by
  constructor
  · rw [d.query t ht]
    refine ⟨fun i => (narrow ln v (1930+i.val/512) t.val i.val ?_).2⟩
    unfold Direct
    omega
  intro i hi
  have w : Q4Words.wide (address t i)=true := by
    simp only [Q4Words.wide,address,site,idx,decide_eq_true_eq,
      Nat.mod_eq_of_lt (show 3799+i.val/512<4096 by omega)]
    omega
  have m := v (address t i)
  rw [w,d.margin t ht i,gap,if_neg hi,add_zero] at m
  obtain ⟨r,h,e⟩ := m
  exact ⟨r,h,e.symm⟩

def Moments :=
  ∀ t ∈ active a, Q4Screen.Checks (page a t).header (out a t) (page a t).q
def Scores := ∀ t ∈ active a, ∀ i ∈ (page a t).ids,
  ((page a t).raw i:Base)=(HeadCover.dot (a.m.model.embedding i) (out a t):Base)

/--
id: F6061
from: [I0790, F6058, F6060, F5837, F6048]
keywords: [semantic screen, tied list, output, complete coverage]

The two moment checks and exact scores now discharge the pages
for all predictions of the deterministic trace.
-/
theorem pages {z : Q4Words.Source} (d : Layout a z) (ln : Linked a.x z)
    (v : Q4Words.valid z) (m : Moments a) (s : Scores a) : Pages a := by
  intro j hj
  obtain ⟨t,ht,g,f⟩ := source a j hj
  rw [← f,← g]
  exact ⟨(read a d ln v t ht).1,m t ht,s t ht,(read a d ln v t ht).2⟩

end
end Akita.Q4List
