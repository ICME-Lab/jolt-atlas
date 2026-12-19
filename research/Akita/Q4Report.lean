import Akita.Q4Upgrade
import Akita.Q4CountPay

/-! I0802. All reported entries refer to the input response,
including entries after the first difference. -/
namespace Akita.Q4Report
open Q4Request Q4Screen Q4Semantics Finset
open scoped Classical
noncomputable section
variable {k : ℕ} (r : Request) (out : ℕ → Word)

def target (j : ℕ) := r.ids (r.prompt+j)
def differences := (range r.response).filter fun j => out j≠target r j
def first := if h : (differences r out).Nonempty then some ((differences r out).min' h) else none
def ending :=
  (∀ j<r.response-1, ¬stop (target r j)) ∧
    (stop (target r (r.response-1)) ∨ r.limit=r.response)

structure Report (r : Request) where
  predictions : Fin r.response → Word
  count : ℕ
  firstDifference : Option ℕ
  boundaryOK : Bool
  generated : Bool

def reply : Report r :=
  ⟨fun i => out i.val,((range r.response).filter fun j => out j=target r j).card,
    first r out,decide (ending r),decide (first r out=none ∧ ending r)⟩

/--
id: F6385
from: [I0802, F5838, F5840]
keywords: [first difference, number of matches, no difference, supplied prefixes]

The positions are zero based. The reported count includes matches
after a disagreement, and no difference means all predictions match.
-/
theorem comparison :
    (reply r out).count+(differences r out).card=r.response ∧
    ((reply r out).firstDifference=none ↔ ∀ j<r.response, out j=target r j) := by
  have m := card_filter_add_card_filter_not (s:=range r.response) (p:=fun i => out i=target r i)
  refine ⟨m.trans (card_range _),?_⟩
  change first r out=none ↔ _
  unfold first
  split
  · rename_i h
    obtain ⟨j,t⟩ := h
    obtain ⟨hj,b⟩ := mem_filter.mp t
    exact iff_of_false (by simp) (fun ok => b (ok _ (mem_range.mp hj)))
  rename_i h
  exact iff_of_true rfl (fun j hj => by
    by_contra n
    exact h ⟨j,mem_filter.mpr ⟨mem_range.mpr hj,n⟩⟩)

/--
id: F6386
from: [I0802, F6385]
keywords: [first disagreement, least index, expected position, ordered comparison]

Every reported difference is the first position with unequal IDs.
-/
theorem difference {j : ℕ} (h : (reply r out).firstDifference=some j) :
    j<r.response ∧ out j≠target r j ∧ ∀ i<j, out i=target r i := by
  change first r out=some j at h
  unfold first at h
  split at h
  · rename_i ne
    have e := Option.some.inj h
    subst j
    obtain ⟨a,b⟩ := mem_filter.mp (min'_mem _ ne)
    have u := mem_range.mp a
    refine ⟨u,b,fun i hi => ?_⟩
    by_contra v
    exact hi.not_ge (min'_le _ _ (mem_filter.mpr ⟨mem_range.mpr (hi.trans u),v⟩))
  contradiction

/--
id: F6387
from: [I0802, F5838, F5840, F6385]
keywords: [boundary, last response, first stop, strict Boolean, generated]

The last-token check and the search over its predecessors in
policy.rs are equivalent to the boundary in the causal theorem.
-/
theorem stopRule :
    ((reply r out).boundaryOK=true ↔ boundary r r.ids) ∧
    ((reply r out).generated=true ↔ accepts r out) := by
  have a : ending r ↔ boundary r r.ids := by
    have h := r.hr
    have m : r.prompt+(r.response-1)=r.prompt+r.response-1 := by omega
    unfold ending target boundary StrictChain.boundary
    rw [m]
    constructor
    · rintro ⟨p,q⟩
      refine ⟨h,r.length.1,q.imp_right Eq.symm,fun i u v => ?_⟩
      simpa only [Nat.add_sub_of_le u] using p (i-r.prompt) (by omega)
    rintro ⟨_,_,q,p⟩
    exact ⟨fun j t => p (r.prompt+j) (by omega) (by omega),q.imp_right Eq.symm⟩
  refine ⟨decide_eq_true_iff.trans a,decide_eq_true_iff.trans ?_⟩
  exact and_congr (comparison r out).2 a

variable (m : Network k)

def expected := reply r (predict (machine m) r)
def result (u : Report r) :=
  u=expected r m ∧ (u.generated=true ↔ claim (machine m) r)

/--
id: F6388
from: [I0802, F5840, F5876, F6387]
keywords: [all report fields, strict claim, inspect, validated request, causality]

Truth of the predictions on precisely the response interval
determines every field. Strict success gives the prompt-only claim.
-/
theorem sound (u : ∀ j<r.response, out j=predict (machine m) r j) :
    result r m (reply r out) := by
  have terms (j) (hj : j ∈ range r.response) := u j (mem_range.mp hj)
  have ds : differences r out=differences r (predict (machine m) r) :=
    filter_congr fun i h => by rw [terms i h]
  have a : first r out=first r (predict (machine m) r) := by
    unfold first
    simp only [ds]
  have v : ((range r.response).filter fun j => out j=target r j)=
      ((range r.response).filter fun j => predict (machine m) r j=target r j) :=
    filter_congr fun i h => by rw [terms i h]
  refine ⟨?_,(stopRule r out).2.trans (strict _ _ _ u)⟩
  have o : (fun i : Fin r.response => out i.val)=fun i => predict (machine m) r i.val :=
    funext fun i => u _ i.isLt
  simp only [expected,reply,v,a,o]

end
end Akita.Q4Report
