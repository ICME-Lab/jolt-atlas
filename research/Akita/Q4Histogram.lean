import Akita.Q4Labels
import Akita.Q4Tape
import Akita.Q4Words
import Akita.GuardedHistogram

/-! I0785. The actual two-column table and one guarded late pole.
The statement about bins is insensitive to duplicate slots. -/
namespace Akita.Q4Histogram
open Q4Tape Q4Labels Q4Field Finset Polynomial Suffix LateResidues ColumnLookup
open scoped Q4Field
noncomputable section

abbrev Lines := Line → E
def rows := Q4Words.enumeration Line
def keys (b : Book) := addr b ∘ unpack
def domain (b : Book) := rows.image (keys b)
def totals (b : Book) (h : Lines) := bins rows (keys b) h
def labels (b : Book) (h : Lines) (z : E) :=
  ∑ j ∈ rows, h j * physical b z (unpack j)
def query (b : Book) (h : Lines) (p : E) :=
  ∑ j ∈ rows, h j / (p-keys b j)

abbrev Occ := Fin 963182592
structure Input where
  b : Book
  s : Finset Occ
  u : Occ → E
  w : Occ → Fin 2 → E
  m : E[X]
  cubic : m.natDegree≤3

def Match (v : Input) (z : E) (h : Lines) :=
  ∀ x ∈ poles v.s v.u (domain v.b),
    bins v.s v.u (weights v.w z) x=pad (domain v.b) (totals v.b h) x

def Valid (v : Input) :=
  (∀ i ∈ v.s, v.u i ∈ domain v.b) ∧
    v.m.coeff 2=∑ i ∈ v.s, ∑ j, v.w i j * values v.b (v.u i) j

def Pole (v : Input) (z : E) (h : Lines) (p : E) :=
  p ∉ poles v.s v.u (domain v.b) ∧
  (∑ i ∈ v.s, weights v.w z i/(p-v.u i))=query v.b h p

/--
id: F5932
from: [I0785, F5920, F5926, E05546]
keywords: [rational support, occurrence slots, histogram, distinct keys, degree budget]

Count the full active address sets even when a row is inactive in
the request. The surplus in the final slab is handled separately.
-/
theorem budget (v : Input) :
    v.s.card<RoundTie.P ∧ v.s.card+(domain v.b).card-1≤971571199 ∧
    (684*512*1024+1152*(1024*1025/2)=963182592 : Prop) ∧
    (3*2^28+2^27+2^25=963182592+2^23+1507328 : Prop) := by
  have a := card_le_univ v.s
  have b := (card_image_le (f:=keys v.b) (s:=rows)).trans (card_le_univ _)
  rw [Fintype.card_fin] at a b
  exact ⟨a.trans_lt (by decide),by unfold domain; omega,by decide,by decide⟩

/--
id: F5933
from: [I0785, F0949, F5929]
keywords: [histogram, label agreement, duplicate addresses, aggregate late vector]

The pole query always regroups. The label sum regroups under the
early stability premise. No positivity of the submitted weights is used.
-/
theorem regroup (b : Book) (h : Lines) (z p : E) :
    query b h p = (∑ x ∈ domain b, totals b h x/(p-x)) ∧
    (Q4Early.Stable b.gate b.ext →
      labels b h z=∑ x ∈ domain b, totals b h x*readAt (values b) z x) := by
  have cover : ∀ i ∈ rows, keys b i ∈ domain b := fun _ hi => mem_image_of_mem _ hi
  constructor
  · simp only [query,div_eq_mul_inv]
    exact LateResidues.regroup rows (keys b) h (domain b) cover (fun x => (p-x)⁻¹)
  intro st
  refine Eq.trans ?_ (LateResidues.regroup rows (keys b) h (domain b) cover (readAt (values b) z))
  exact sum_congr rfl fun i _ => congrArg (h i * ·) ((agreement b).mp st i z)

/--
id: F5934
from: [I0785, F1810, F5554, F5932, F5933]
keywords: [one pole, late slot weights, conditional degree, guarded query]

At the late cut both z and the submitted weights are fixed. Even if
all the keys are distinct there are fewer than 232 times 2^22 roots.
-/
theorem late (v : Input) (z : E) (h : Lines) (bad : ¬Match v z h)
    (s : Finset E) (ok : ∀ p ∈ s, Pole v z h p) : s.card≤971571199 := by
  unfold Match at bad
  push Not at bad
  obtain ⟨x,a,w⟩ := bad
  have eq := ColumnLookup.late v.s v.u (weights v.w z) (domain v.b) (totals v.b h)
    ⟨x,a,sub_ne_zero.mpr w⟩ s (fun p hp => (ok p hp).1)
    (fun p hp => (ok p hp).2.trans (regroup _ _ z _).1)
  exact eq.2.trans (budget v).2.1

/--
id: F5935
from: [I0785, F1806, F1808, F1809, F5917, F5932, F5933]
keywords: [two columns, support, adaptive histogram, uniform coefficient, cancellation]

Before z the occurrence polynomials, function and cubic are fixed.
The late slot vector may depend arbitrarily on z. A missing typed
key costs two units, a wrong target with full support costs three.
-/
theorem coefficient (v : Input) (st : Q4Early.Stable v.b.gate v.b.ext)
    (bad : ¬Valid v) (s : Finset E)
    (pass : ∀ z ∈ s, ∃ h, Match v z h ∧ v.m.eval z=labels v.b h z) :
    s.card≤3 := by
  by_cases cov : ∀ i ∈ v.s, v.u i ∈ domain v.b
  · apply ColumnLookup.early v.s v.u v.w (values v.b) v.m v.cubic (fun e => bad ⟨cov,e⟩)
    intro z hz
    obtain ⟨h,bin,eq⟩ := pass z hz
    rw [eq,(regroup _ _ _ 0).2 st]
    by_contra ne
    obtain ⟨x,hx,u⟩ := mismatch v.s v.u v.w (values v.b) (domain v.b) z (totals v.b h)
      (.inr ⟨cov,Ne.symm ne⟩)
    exact u (sub_eq_zero.mpr (bin x hx))
  push Not at cov
  obtain ⟨i,hi,ne⟩ := cov
  refine (missed v.s v.u v.w (budget v).1 i hi s ?_).trans (by decide)
  intro z hz
  obtain ⟨h,bin,_⟩ := pass z hz
  rw [bin _ (mem_union_left _ (mem_image_of_mem _ hi)),pad,if_neg ne]

variable {Ω : Type*} [Fintype Ω] {P R : Ω → Prop}
def Late (P R : Ω → Prop) :=
  ∃ x : Draw Ω E, ∀ w, ∃ (v : Input) (z : E) (h : Lines), ∀ a,
    (P (x.put w a) → Pole v z h a) ∧ (Match v z h → R (x.put w a))

def Column (P R : Ω → Prop) :=
  ∃ x : Draw Ω E, ∀ w, ∃ v : Input, Q4Early.Stable v.b.gate v.b.ext ∧ ∀ a,
    (P (x.put w a) → ∃ h, Match v a h ∧ v.m.eval a=labels v.b h a) ∧
    (Valid v → R (x.put w a))

/--
id: F5936
from: [I0785, F5892, F5934]
keywords: [histogram error, fixed late vector, ideal pole trial]

The loss at the successful late sample, before any work accounting.
-/
theorem Late.cost (c : Late P R) : Cost (Q E) 971571199 P R := by
  obtain ⟨x,step⟩ := c
  apply Q4Tape.scalar x
  intro w s pass
  obtain ⟨v,z,h,f⟩ := step w
  by_cases m : Match v z h
  · have empty : s=∅ := eq_empty_of_forall_notMem
      fun a e => (pass a e).2 ((f a).2 m)
    simp [empty]
  exact late v z h m s fun a e => (f a).1 (pass a e).1

/--
id: F5937
from: [I0785, I0784, F5892, F5935]
keywords: [lookup support, adaptive commitment, shared column, fixed labels]

Backward transfer across the earlier column sample with no
conditioning on what histogram will later be selected.
-/
theorem Column.cost (c : Column P R) : Cost (Q E) 3 P R := by
  obtain ⟨x,step⟩ := c
  apply Q4Tape.scalar x
  intro w s pass
  obtain ⟨v,st,f⟩ := step w
  by_cases m : Valid v
  · have empty : s=∅ := eq_empty_of_forall_notMem
      fun a e => (pass a e).2 ((f a).2 m)
    simp [empty]
  exact coefficient v st m s fun a e => (f a).1 (pass a e).1

end
end Akita.Q4Histogram
