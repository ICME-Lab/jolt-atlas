import Akita.Q4RationalWalk
import Akita.Q4Delta

/-! I0807. Eliminate the later histogram from the information
passed to the first checkpoint. All quantities in Boundary
are determined by the earlier candidate and earlier replies. -/
namespace Akita.Q4Bridge
open Q4Field Q4Question Q4Histogram Q4Delta Q4Lookup
  Finset ColumnLookup Suffix
open scoped Q4Field
noncomputable section

variable (v : Input) (z : E)
def Boundary :=
  (∀ i ∈ v.s, v.u i ∉ domain v.b → LateResidues.bins v.s v.u (weights v.w z) (v.u i)=0) ∧
  (covered v → stable v → v.m.eval z=(message v.s v.u v.w (Q4Labels.values v.b)).eval z)

/--
id: F6528
from: [I0807, F5933, F6429, F6432, E05713]
keywords: [second checkpoint, histogram elimination, missing bins, cubic at one point]

Both parts of the intermediate condition follow at the late
checkpoint from a genuine match and the posted equation, for
every choice of the histogram even at ambiguous keys.
-/
theorem forget (h : Lines) (b : Match v z h)
    (e : v.m.eval z=labels v.b h z) : Boundary v z := by
  constructor
  · intro i hi ne
    rw [b _ (mem_union_left _ (mem_image_of_mem _ hi)),LateResidues.pad,if_neg ne]
  intro c a
  rw [e,Q4Delta.total _ _ _ c b,gap,Q4Delta.zero _ _ a,mul_zero,add_zero]

/--
id: F6529
from: [I0807, F1806, F1808, F5932, F6528]
keywords: [early input, fixed polynomial, late independence, at most three, lookup]

Before the column draw only the occurrence list and posted
cubic are needed. This loss test has no quantifier over later
histograms or future transcripts.
-/
theorem few (bad : ¬(stable v → Valid v)) (s : Finset E)
    (ok : ∀ x ∈ s, Boundary v x) : s.card≤3 := by
  obtain ⟨st,ne⟩ := Classical.not_imp.mp bad
  by_cases a : covered v
  · exact ColumnLookup.early _ _ _ _ _ v.cubic (fun e => ne ⟨a,e⟩) s
      fun x hx => (ok x hx).2 a st
  unfold covered at a
  push Not at a
  obtain ⟨i,hi,f⟩ := a
  exact (missed v.s v.u v.w (budget v).1 i hi s
    (fun x hx => (ok x hx).1 i hi f)).trans (by decide)

/--
id: F6530
from: [I0807, F6508, F6528, F6529]
keywords: [first checkpoint, column answer, recovery from boundary, three units]

The first segment consumes the condition of the second.
Stability is still explicit at this step.
-/
theorem recover {b : Book} (safe : Safe b)
    (t : Seen b 3 (stable v → Valid v) (Boundary v) z) (ok : Boundary v z) :
    stable v → Valid v := by
  apply safe.read t ok (by decide)
  exact fun h s u => Nat.mul_le_mul_right _ (few _ h s u)

open Q4Guarded
variable {b : Book} (u : Work) (s : Q4Words.Source) (r : E × E)
def original :=
  u ∈ pass 24 ∧ Seen b 128 (Q4Words.valid s)
    (fun a : Work × E × E => a.1 ∈ pass 24 ∧ Q4Words.passes s a.2) (u,r)
def revised :=
  u ∈ pass 24 ∧ Seen b 128 (Q4OneDraw.exactCounts s)
    (fun a : Work × E × E => a.1 ∈ pass 24 ∧ Q4OneDraw.receipt s a.2) (u,r)
def later (h : Lines) (p : E) :=
  u ∈ pass 22 ∧ Seen b 232 (Match v z h)
    (fun a : Work × E => a.1 ∈ pass 22 ∧ Pole v z h a.2) (u,p)

/--
id: F6531
from: [I0807, F6413, F6508]
keywords: [first work question, original range predicate, one shared response]

One attempt includes the required 24 work bits and both poles.
This version uses the original word and bit products.
-/
theorem words (safe : Safe b) (t : original (b:=b) u s r) (h : Q4Words.passes s r) :
    Q4Words.valid s := by
  apply safe.read t.2 ⟨t.1,h⟩ (by decide)
  intro bad a e
  rw [show Q E=denom from Q4Field.size]
  exact Q4Guarded.first s a (fun x hx => (e x hx).1) (.inl ⟨bad,fun x hx => (e x hx).2⟩)

/--
id: F6532
from: [I0807, F6316, F6413, F6508]
keywords: [first work question, independent counts, conditional word assertion]

The revised test uses the same two poles and checks count truth
even on a branch with no usable interpretation for the word test.
-/
theorem counts (safe : Safe b) (t : revised (b:=b) u s r) (h : Q4OneDraw.receipt s r) :
    Q4OneDraw.exactCounts s := by
  apply safe.read t.2 ⟨t.1,h⟩ (by decide)
  intro bad a e
  rw [show Q E=denom from Q4Field.size]
  exact Q4Guarded.first s a (fun x hx => (e x hx).1) (.inr ⟨bad,fun x hx => (e x hx).2⟩)

/--
id: F6533
from: [I0807, F6414, F6508, F6528]
keywords: [second work question, pole, histogram commitment, adaptive choice, boundary]

The second guarded question uses the fixed histogram and
the earlier column answer. Its output to the prior segment
does not mention either the histogram or this new answer.
-/
theorem rational (h : Lines) (p : E) (safe : Safe b) (t : later (b:=b) v z u h p)
    (ok : Pole v z h p) (e : v.m.eval z=labels v.b h z) : Boundary v z := by
  apply forget v z h _ e
  apply safe.read t.2 ⟨t.1,ok⟩ (by decide)
  intro bad a f
  rw [show Q E=denom from Q4Field.size]
  exact Q4Guarded.second v z h a (fun x hx => (f x hx).1) bad (fun x hx => (f x hx).2)

end
end Akita.Q4Bridge
