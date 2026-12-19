import Akita.Q4Public

/-! I0802. Public equality forces both lanes to be wrong. Count
once under arbitrary dependence and twice under a chronological
fiber condition. All outcomes include possible rejection. -/
namespace Akita.Q4Double
open Q4Request Q4Semantics Q4Report Q4Public Q4Tape Finset Suffix
open scoped Classical
noncomputable section

variable {k : ℕ} {A B : Type*} {q d e g : ℕ}
variable (r : Request) (m : Network k)
def combine (x y : Option (Report r)) := if x=y then x else none
def join (a b : Read r A) : Read r A := fun w => combine r (a w) (b w)

/--
id: F6395
from: [I0802, F5842, F5877, F6388]
keywords: [pair, equality of reports, framing, wrong public answer]

When the pair reports a value, both traversals reported exactly
that value. Either correct traversal suffices, including when the
report is a disagreement.
-/
theorem both (a b : Read r A) (w : A) (bad : ¬correct r m (join r a b) w) :
    ¬correct r m a w ∧ ¬correct r m b w := by
  have u (v) (h : join r a b w=some v) : a w=some v ∧ b w=some v := by
    unfold join combine at h
    split at h
    · rename_i t
      exact ⟨h,t.symm.trans h⟩
    contradiction
  exact ⟨fun t => bad (fun v h => t _ (u v h).1),fun t => bad (fun v h => t _ (u v h).2)⟩

variable [Fintype A] [Fintype B]

omit [Fintype B] in
/--
id: F6396
from: [I0802, F5894, F6395]
keywords: [correlated lanes, no product, arbitrary tapes, single rate]

Without two chronological bounds one may still use either
single-lane guarantee on its own covered event.
-/
theorem correlated (a b : Read r A) (s t : A → Prop)
    (u : Cost q d s (correct r m a)) (v : Cost q e t (correct r m b)) :
    Cost q (min d e) (fun w => s w ∧ t w) (correct r m (join r a b)) := by
  rcases le_total d e with h|h
  · rw [min_eq_left h]
    exact u.map fun w z n => ⟨z.1,(both _ _ _ _ w n).1⟩
  rw [min_eq_right h]
  exact v.map fun w z n => ⟨z.2,(both _ _ _ _ w n).2⟩

/--
id: F6397
from: [I0802, F4008, F5891]
keywords: [finite tapes, fiber count, first coordinate, arbitrary event]

A full failure count is the sum of conditional counts.
-/
theorem fibers (s t : A × B → Prop) :
    (fails s t).card=∑ i : A, (fails (fun j => s (i,j)) (fun j => t (i,j))).card := by
  simp only [fails,card_filter,Fintype.sum_prod_type]

/--
id: F6398
from: [I0802, F4008, F4037, F4043, F6397]
keywords: [chronological pair, adaptive second lane, first failure, product bound]

The first event is determined by the first tape alone. The second
can depend on every bit of that tape. Only failure over those first
tapes needs a second price. There is no reverse conditioning.
-/
theorem sequential {s u : A → Prop} {a b : A → B → Prop}
    (x : Cost q d s u) (y : ∀ i, Cost g e (a i) (b i)) :
    Cost (q*g) (d*e) (fun w : A × B => s w.1 ∧ a w.1 w.2)
      (fun w => u w.1 ∨ b w.1 w.2) := by
  let start := fun w : A × B => s w.1 ∧ a w.1 w.2
  let done := fun w : A × B => u w.1 ∨ b w.1 w.2
  have h : (fails start done).card*g≤(fails s u).card*(e*Fintype.card B) := by
    rw [fibers,sum_mul]
    have eq : (fails s u).card*(e*Fintype.card B)=
        ∑ i : A, if s i ∧ ¬u i then e*Fintype.card B else 0 := by
      rw [← sum_filter,sum_const,smul_eq_mul]
      rfl
    rw [eq]
    refine sum_le_sum fun i _ => ?_
    by_cases c : s i ∧ ¬u i
    · rw [if_pos c]
      simpa only [start,done,fails,c.1,not_or,c.2,not_false_eq_true,true_and] using
        (show (fails (a i) (b i)).card*g≤e*Fintype.card B from y i)
    rw [if_neg c]
    have z : fails (fun j => start (i,j)) (fun j => done (i,j))=∅ := by
      apply eq_empty_of_forall_notMem
      intro j hj
      simp only [fails,mem_filter] at hj
      obtain ⟨_,p,n⟩ := hj
      exact c ⟨p.1,fun v => n (Or.inl v)⟩
    simp [z]
  change (fails start done).card*(q*g)≤d*e*Fintype.card (A × B)
  rw [Fintype.card_prod]
  calc
    _ = (fails start done).card*g*q := by ring
    _ ≤ (fails s u).card*(e*Fintype.card B)*q := Nat.mul_le_mul_right _ h
    _ = (fails s u).card*q*(e*Fintype.card B) := by ring
    _ ≤ d*Fintype.card A*(e*Fintype.card B) := Nat.mul_le_mul_right _ x
    _ = _ := by ring

def paired (a : Read r A) (b : A → Read r B) : Read r (A × B) :=
  fun w => combine r (a w.1) (b w.1 w.2)

/--
id: F6399
from: [I0802, F6394, F6395, F6398]
keywords: [shared lead, pair of reports, adaptive second lane, covered events]

This product is for chronological conditional guarantees, which can
be supplied by the two application theorems after fixing the lead.
-/
theorem price {a : Read r A} {b : A → Read r B} {s : A → Prop} {t : A → B → Prop}
    (x : Cost q d s (correct r m a)) (y : ∀ i, Cost g e (t i) (correct r m (b i))) :
    Cost (q*g) (d*e) (fun w : A × B => s w.1 ∧ t w.1 w.2)
      (correct r m (paired r a b)) := by
  apply (sequential x y).map
  intro w h n
  have p := both r m (fun v : A × B => a v.1) (fun v => b v.1 v.2) w n
  exact ⟨h,fun z => z.elim p.1 p.2⟩

/--
id: F6400
from: [I0802, F4008, F6397, F6399]
keywords: [averaging, uniform lead, conditional guarantee, shared randomness]

Apply a uniform conditional guarantee over a preselected lead
distribution, including all prior randomness. This does not cover
selecting the lead after observing responses.
-/
theorem average (s t : A × B → Prop)
    (each : ∀ i, Cost q d (fun j => s (i,j)) (fun j => t (i,j))) :
    Cost q d s t := by
  unfold Cost bound
  rw [fibers,sum_mul]
  refine (sum_le_sum (fun i _ => show
    (fails (fun j => s (i,j)) (fun j => t (i,j))).card*q≤d*Fintype.card B from each i)).trans ?_
  rw [sum_const,card_univ,smul_eq_mul,Fintype.card_prod]
  exact le_of_eq (by ring)

end
end Akita.Q4Double
