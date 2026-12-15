import Akita.TraceInputs

/-! A client is fixed in advance. A bad transition can occur at a
different place for each tape. The final token need not be fixed in advance. -/
namespace Akita.LinkedOutputs
open Finset LayerGroups Suffix Tagged Transcript
noncomputable section
variable {T S Y F I : Type*} [Fintype T] [DecidableEq T] {q d l m n k : ℕ}

def slips (f : ℕ → S → S) : {l : ℕ} → Chain T S l → S → V T l → Prop
  | 0, .stop, _, _ => False
  | j+1, .send z ok next, x, r =>
    r 0 ∈ ok ∧ (z ≠ f j x ∨ slips f (next (r 0)) z (Fin.tail r))

/--
id: F1601
from: [I0241, F1027, F1028, F1029]
keywords: [adaptive output, first false transition, passing prefix, conditional probability]

Any accepted incorrect prefix fits one uniform bound. An error later
hidden by a correct output is included. No fixed final answer is used.
-/
theorem prefixRisk (f : ℕ → S → S) (c : Chain T S l) (x : S)
    (valid : localBound f q d c x) (a : Finset (V T l))
    (pass : ∀ r ∈ a, slips f c x r) : bound q d a := by
  induction c generalizing x with
  | stop => exact ComparisonRisk.none _ _ _ fun r hr => pass r hr
  | @send j z ok next ih =>
    let e : T × V T j ≃ V T (j+1) := Fin.consEquiv (fun _ => T)
    let b := a.map e.symm.toEmbedding
    have step : ∀ r ∈ b, r.1 ∈ ok ∧ (z ≠ f j x ∨ slips f (next r.1) z r.2) := by
      intro r hr
      have h : e r ∈ a := by
        obtain ⟨u,hu,he⟩ := mem_map.mp hr
        change e.symm u = r at he
        simpa [← he]
      simpa [slips,e,Fin.consEquiv] using pass (e r) h
    have hb : bound q d b := by
      obtain ⟨here,more⟩ := valid
      by_cases good : z = f j x
      · refine ComparisonRisk.liftLast b _ _ (fun t => ih t z (more t) _ ?_)
        intro u hu
        exact (step (t,u) (mem_filter.mp hu).2).2.resolve_left (fun h => h good)
      exact ComparisonRisk.liftFirst b ok q d (here good) fun r hr => (step r hr).1
    unfold bound at *
    rw [← Fintype.card_congr e]
    simpa only [b,card_map] using hb

omit [Fintype T] [DecidableEq T] in
/--
id: F1602
from: [I0241]
keywords: [state transition, output rule, deterministic decoding, first error]

Given a passing tape, any wrong observation of the final state
implies a passing incorrect prefix, even for a non-injective output map.
-/
theorem witness (f : ℕ → S → S) (c : Chain T S l) (x y : S) (read : S → Y)
    (r : V T l) (pass : accepts c x y r)
    (bad : read (LayerGroups.eval f l x) ≠ read y) : slips f c x r := by
  induction c generalizing x with
  | stop => exact (bad (congrArg read pass)).elim
  | @send j z ok next ih =>
    refine ⟨pass.1, or_iff_not_imp_left.mpr ?_⟩
    intro hz
    have eq : z = f j x := not_not.mp hz
    refine ih (r 0) z (Fin.tail r) pass.2 ?_
    rw [eq]
    exact bad

/--
id: F1603
from: [I0241, F1601, F1602]
keywords: [adaptive output, per-request verification, interactive proof, linked layers]

Each accepting tape may have its own incorrect final token. There
is no multiplicative cost for the vocabulary or the number of blocks.
-/
theorem adaptive (f : ℕ → S → S) (c : Chain T S l) (x : S) (read : S → Y)
    (valid : localBound f q d c x) (a : Finset (V T l))
    (pass : ∀ r ∈ a, ∃ y, accepts c x y r ∧ read (LayerGroups.eval f l x) ≠ read y) :
    bound q d a := by
  refine prefixRisk f c x valid a ?_
  intro r hr
  obtain ⟨y,h,bad⟩ := pass r hr
  exact witness f c x y read r h bad

variable [Field F] [Fintype F] [DecidableEq F] [Fintype I] [DecidableEq I]

def cert (a : Finset (TraceInputs.Tape F I m n k)) : Prop :=
  ∃ (t : I → Fin m → Table n F)
    (s h : Tags F I m n → Messages F 1 k) (x y : Tags F I m n → F)
    (feat : Tags F I m n → V F k → Messages F 2 10)
    (time : Tags F I m n → V F k → V F 10 → Messages F 9 10),
    (∀ i j, (t i j).arity ≤ 24) ∧ (∃ i, Entry.wrong (t i)) ∧
    (∀ z, x z - y z = value t z) ∧
    ∀ r ∈ a, run (time r.1 r.2.1 r.2.2.1)
      (run (feat r.1 r.2.1) (run (s r.1) 0 r.2.1 -
      (run (h r.1) (y r.1) r.2.1 - TraceInputs.scale r.2.1*x r.1)) r.2.2.1) r.2.2.2 = 0

def linked (f : ℕ → S → S) :
    {l : ℕ} → Chain (TraceInputs.Tape F I m n k) S l → S → Prop
  | 0, .stop, _ => True
  | j+1, .send z ok next, x =>
    (z ≠ f j x → cert ok) ∧ ∀ a, linked f (next a) z

/--
id: F1604
from: [I0241, F1600, F1603]
keywords: [adaptive token, local trace, linked model blocks, conditional soundness]

If each wrong transition has the fixed local residual certificate,
the feature and time continuation costs at most 196 field units for
any wrong answer to the fixed request, even one selected afterwards.
-/
theorem withTrace (hc : Good F 1) (hf : Good F 2) (ht : Good F 9)
    (col : k ≤ 20) (f : ℕ → S → S) (c : Chain (TraceInputs.Tape F I m n k) S l)
    (x : S) (read : S → Y) (valid : linked f c x)
    (a : Finset (V (TraceInputs.Tape F I m n k) l))
    (pass : ∀ r ∈ a, ∃ y, accepts c x y r ∧ read (LayerGroups.eval f l x) ≠ read y) :
    bound (Q F) 196 a := by
  refine adaptive f c x read ?_ a pass
  clear pass a
  induction c generalizing x with
  | stop => trivial
  | @send j z ok next ih =>
    obtain ⟨here,more⟩ := valid
    refine ⟨fun hz => ?_, fun r => ih r z (more r)⟩
    obtain ⟨t,s,h,u,v,feat,time,small,bad,start,finish⟩ := here hz
    exact TraceInputs.risk hc hf ht t small bad col s h u v start feat time ok finish
end
end Akita.LinkedOutputs
