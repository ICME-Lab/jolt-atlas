import Akita.Causal

/-! A deterministic contract for an entire supplied request, conditional
on the layer relations. The choice at each offset can use its own fixed tape. -/

namespace Akita.ConnectedClaim

open Causal
variable {X Y : Type*}

/--
id: F3770
from: [I0559, F0186]
keywords: [causal induction, representation invariant, integer inference, prefill]

An invariant for every input and every causal transition holds everywhere
in the supplied rectangle, including the prefill and the last source row.
-/
theorem carry (step : ℕ → Layer X) (input : ℕ → X) (rep : ℕ → ℕ → X → Prop)
    (n t : ℕ) (init : ∀ i < t, rep 0 i (input i))
    (next : ∀ l < n, ∀ i < t, ∀ w : Fin (i+1) → X,
        (∀ j, rep l j.val (w j)) → rep (l+1) i (step l i w)) :
    ∀ l ≤ n, ∀ i < t, rep l i (forward step input l i) := by
  intro l
  induction l with
  | zero => exact fun _ => init
  | succ l ih =>
    intro hl i hi
    rw [forward]
    exact next l hl i hi _ (fun j => ih (by omega) j.val (by omega))

def generate (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y) (p n : ℕ)
    (initial : ℕ → Y) : ℕ → ℕ → Y
  | 0 => initial
  | j+1 =>
    let before := generate step embed pick p n initial j
    fun i => if i = p+j then pick j (forward step (embed ∘ before) n (p+j-1)) else before i

/--
id: F3771
from: [I0559, F0211]
keywords: [causal replay, public random tape, prefix stability]

Even with offset-dependent choices earlier writes remain intact.
-/
theorem stable (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y) (p n : ℕ)
    (initial : ℕ → Y) {j r i : ℕ} (l : j ≤ r) (early : i < p+j) :
    generate step embed pick p n initial r i = generate step embed pick p n initial j i := by
  induction r, l using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
    rw [generate]
    simpa only [if_neg (show i ≠ p+k by omega)] using ih

/--
id: F3772
from: [I0559, F0186, F0212, F3771]
keywords: [causal replay, public random tape, batched predictions]

Each prediction can use an arbitrary fixed choice rule at its offset.
The initial array after the prompt need not be disclosed or constrained.
-/
theorem batch (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y) (p n r : ℕ)
    (initial ids : ℕ → Y) (hp : 0 < p) (prompt : ∀ i < p, initial i = ids i) :
    (∀ j < r, pick j (forward step (embed ∘ ids) n (p+j-1)) = ids (p+j)) ↔
    (∀ i < p+r, generate step embed pick p n initial r i = ids i) := by
  let g := generate step embed pick p n initial
  have one (j : ℕ) (h : ∀ i < p+j, g j i = ids i) :
      g (j+1) (p+j) = pick j (forward step (embed ∘ ids) n (p+j-1)) := by
    have e := prefix_eq step (embed ∘ g j) (embed ∘ ids) n (p+j-1)
      (fun i hi => congrArg embed (h i (by omega)))
    change generate step embed pick p n initial (j+1) _ = _
    rw [generate]
    simpa only [if_pos rfl] using congrArg (pick j) e
  constructor
  · intro claims
    induction r with
    | zero => exact prompt
    | succ r ih =>
      have prior := ih (fun j hj => claims j (by omega))
      intro i hi
      by_cases last : i = p+r
      · subst i
        exact (one r prior).trans (claims r (by omega))
      · exact (stable step embed pick p n initial (Nat.le_succ r) (by omega : i < p+r)).trans
          (prior i (by omega))
  · intro h j hj
    have cut (k : ℕ) (hk : k ≤ r) (i : ℕ) (hi : i < p+k) : g k i = ids i :=
      (stable step embed pick p n initial hk hi).symm.trans (h i (by omega))
    exact (one j (cut j (by omega))).symm.trans (cut (j+1) (by omega) (p+j) (by omega))

def endsAt (stop : Y → Prop) (p r : ℕ) (ids : ℕ → Y) : Prop :=
  0 < r ∧ stop (ids (p+r-1)) ∧ ∀ i, p ≤ i → i < p+r-1 → ¬stop (ids i)

/--
id: F3773
from: [I0559, F3770]
keywords: [complete response, per-position prediction, causal inference, output boundary]

There are p+r−1 source rows. Every reported response
decision then agrees with the policy evaluated on the supplied history.
-/
theorem decisions (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y)
    (p n r : ℕ) (ids reported : ℕ → Y) (hp : 0 < p)
    (rep : ℕ → ℕ → X → Prop)
    (init : ∀ i < p+r-1, rep 0 i (embed (ids i)))
    (next : ∀ l < n, ∀ i < p+r-1, ∀ w : Fin (i+1) → X,
        (∀ j, rep l j.val (w j)) → rep (l+1) i (step l i w))
    (head : ∀ j < r, ∀ x, rep n (p+j-1) x → reported j = pick j x) :
    ∀ j < r, reported j = pick j (forward step (embed ∘ ids) n (p+j-1)) := by
  intro j hj
  apply head j hj
  exact carry step (embed ∘ ids) rep n (p+r-1) init next n le_rfl _ (by omega)

/--
id: F3774
from: [I0559, F0213, F3772, F3773]
keywords: [batched predictions, public random tape, stop tokens, complete response]

Requiring every supplied decision and the first generated stop certifies
exact sequential reproduction through that stop. Prompt stops are immaterial.
-/
theorem accepted (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y)
    (p n r : ℕ) (initial ids reported : ℕ → Y) (stop : Y → Prop)
    (hp : 0 < p) (prompt : ∀ i < p, initial i = ids i)
    (readout : ∀ j < r, reported j = pick j (forward step (embed ∘ ids) n (p+j-1))) :
    ((∀ j < r, reported j = ids (p+j)) ∧ endsAt stop p r ids) ↔
    ((∀ i < p+r, generate step embed pick p n initial r i = ids i) ∧
       endsAt stop p r (generate step embed pick p n initial r)) := by
  have e : (∀ j < r, reported j = ids (p+j)) ↔
      (∀ j < r, pick j (forward step (embed ∘ ids) n (p+j-1)) = ids (p+j)) := by
    refine forall_congr' fun j => forall_congr' fun hj => ?_
    rw [readout j hj]
  rw [e, batch step embed pick p n r initial ids hp prompt]
  apply and_congr_right
  intro eqs
  unfold endsAt
  apply and_congr_right
  intro hr
  rw [eqs (p+r-1) (by omega)]
  apply and_congr_right
  intro _
  refine forall_congr' fun i => forall_congr' fun _ => forall_congr' fun hi => ?_
  rw [eqs i (by omega)]

/--
id: F3775
from: [I0559, F0186, F3771, F3772, F3773]
keywords: [first mismatch, teacher forcing, prefix stability, policy decision]

At the first mismatch the reported choice still equals the one reached
in sequential generation. This gives no equality at later offsets.
-/
theorem first_difference (step : ℕ → Layer X) (embed : Y → X) (pick : ℕ → X → Y)
    (p n r k : ℕ) (initial ids reported : ℕ → Y)
    (hp : 0 < p) (prompt : ∀ i < p, initial i = ids i)
    (readout : ∀ j < r, reported j = pick j (forward step (embed ∘ ids) n (p+j-1)))
    (hk : k < r) (prior : ∀ j < k, reported j = ids (p+j)) (bad : reported k ≠ ids (p+k)) :
    (∀ i < p+k, generate step embed pick p n initial r i = ids i) ∧
    generate step embed pick p n initial r (p+k) = reported k ∧
    generate step embed pick p n initial r (p+k) ≠ ids (p+k) := by
  have same := (batch step embed pick p n k initial ids hp prompt).mp
    (fun j hj => (readout j (by omega)).symm.trans (prior j hj))
  have choice : generate step embed pick p n initial r (p+k) = reported k := by
    rw [stable step embed pick p n initial (show k+1 ≤ r by omega) (by omega : p+k < p+(k+1))]
    have e := prefix_eq step (embed ∘ generate step embed pick p n initial k)
      (embed ∘ ids) n (p+k-1) (fun i hi => congrArg embed (same i (by omega)))
    rw [generate, readout k hk]
    simpa only [if_pos rfl] using congrArg (pick k) e
  exact ⟨fun i hi => (stable step embed pick p n initial hk.le hi).trans (same i hi),
    choice, choice.symm ▸ bad⟩

end Akita.ConnectedClaim
