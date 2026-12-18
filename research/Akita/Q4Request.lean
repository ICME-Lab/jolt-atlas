import Akita.Q4Ranking

/-! I0780. The proof is about a fixed sequence of token IDs. Only
the causal input tape drops its final target. -/
namespace Akita.Q4Request
open Causal ConnectedClaim Q4Screen Q4Ranking
noncomputable section

structure Request where
  prompt : ℕ
  response : ℕ
  limit : ℕ
  ids : ℕ → Word
  hp : 0<prompt
  hr : 0<response
  length : response≤limit ∧ limit≤1024
  fit : prompt+response-1≤1024

def live (r : Request) := r.prompt+r.response-1
def tape (r : Request) (i : ℕ) := if i<live r then r.ids i else 0
def promptOnly (r : Request) (i : ℕ) := if i<r.prompt then r.ids i else 0
def stop (i : Word) := i.val=151643 ∨ i.val=151645
def boundary (r : Request) (a : ℕ → Word) :=
  StrictChain.boundary stop r.prompt r.response r.limit a
def accepts (r : Request) (out : ℕ → Word) :=
  (∀ j<r.response, out j=r.ids (r.prompt+j)) ∧ boundary r r.ids

def start (m : Model) (i : Word) : Row := fun k => 2^28*m.embedding i k

structure Machine (k : ℕ) where
  model : Model
  step : ℕ → Layer Row
  finalRow : Row → Row
  policy : ℕ → (Fin k → Word × ℤ) → Word
  keep : k=1 ∨ k=20

variable {k : ℕ}

def pick (a : Machine k) (j : ℕ) (x : Row) :=
  a.policy j (leaders a.model (a.finalRow x) k)

def state (a : Machine k) (r : Request) (i : ℕ) :=
  forward a.step (start a.model ∘ tape r) 72 i

def predict (a : Machine k) (r : Request) (j : ℕ) :=
  pick a j (state a r (r.prompt+j-1))

def generated (a : Machine k) (r : Request) :=
  generate a.step (start a.model) (pick a) r.prompt 72 (promptOnly r) r.response

def claim (a : Machine k) (r : Request) :=
  (∀ i<r.prompt+r.response, generated a r i=r.ids i) ∧ boundary r (generated a r)

/--
id: F5838
from: [I0780, E05508]
keywords: [live rows, public encoding, last target, input capacity]

The 1032-word statement contains six header words and the last
target. The causal source stops one position earlier.
-/
theorem positions (r : Request) (j : ℕ) (hj : j<r.response) :
    6+(r.prompt+r.response)<1032 ∧ r.prompt+j-1<live r ∧
    r.prompt+j-1<1024 ∧ r.prompt+j=(r.prompt+j-1)+1 ∧
    tape r (live r)=0 := by
  have hp := r.hp
  have fit := r.fit
  refine ⟨by omega,by unfold live; omega,by omega,by omega,?_⟩
  exact if_neg (lt_irrefl _)

/--
id: F5839
from: [I0780, F0186, F5838]
keywords: [last prediction, causal prefix, prompt and response, zero padding]

The final target never needs to be used as a source position.
-/
theorem truncate (a : Machine k) (r : Request) (j : ℕ) (hj : j<r.response) :
    predict a r j=pick a j
      (forward a.step (start a.model ∘ r.ids) 72 (r.prompt+j-1)) := by
  unfold predict state
  apply congrArg (pick a j)
  apply prefix_eq
  intro i hi
  have h := hi.trans_lt (positions r j hj).2.1
  simp only [Function.comp_apply,tape,if_pos h]

/--
id: F5840
from: [I0780, F3772, F3774, F4033, F5839]
keywords: [strict acceptance, generation, limit, early stop, exact response]

For a truthful report, success of the strict check is equivalent
to sequential generation of exactly the supplied response with a
permitted ending. The initial state uses only the prompt.
-/
theorem strict (a : Machine k) (r : Request) (out : ℕ → Word)
    (report : ∀ j<r.response, out j=predict a r j) :
    accepts r out ↔ claim a r := by
  have eq : (∀ j<r.response, out j=r.ids (r.prompt+j)) ↔
      ∀ i<r.prompt+r.response, generated a r i=r.ids i := by
    unfold generated
    rw [← batch a.step (start a.model) (pick a) r.prompt 72 r.response
      (promptOnly r) r.ids r.hp (fun i h => if_pos h)]
    refine forall_congr' fun j => forall_congr' fun hj => ?_
    rw [report j hj,truncate a r j hj]
  unfold accepts claim
  rw [eq]
  apply and_congr_right
  intro same
  have hp := r.hp
  unfold boundary StrictChain.boundary
  rw [same _ (by omega : r.prompt+r.response-1<r.prompt+r.response)]
  refine and_congr_right fun _ => and_congr_right fun _ =>
    and_congr_right fun _ => forall_congr' fun i => forall_congr' fun _ =>
    forall_congr' fun h => ?_
  rw [same i (by omega)]

/--
id: F5841
from: [I0780, F3770, F3773, F5837, F5838, F5840]
keywords: [readout evidence, causal induction, 36 layers, exact report, strict response]

A local simulation invariant on all live rows supplies the common
reference state. A prediction can be a true report of a disagreement.
-/
theorem connect (a : Machine k) (r : Request) (out : ℕ → Word)
    (rep : ℕ → ℕ → Row → Prop)
    (init : ∀ i<live r, rep 0 i (start a.model (tape r i)))
    (next : ∀ l<72, ∀ i<live r, ∀ w : Fin (i+1) → Row,
      (∀ j, rep l j.val (w j)) → rep (l+1) i (a.step l i w))
    (head : ∀ j<r.response, ∀ x, rep 72 (r.prompt+j-1) x →
      ∃ p : Page k, Evidence a.model (a.finalRow x) p ∧ out j=a.policy j (posted p)) :
    (∀ j<r.response, out j=predict a r j) ∧ (accepts r out ↔ claim a r) := by
  have report (j : ℕ) (hj : j<r.response) : out j=predict a r j := by
    have u := carry a.step (start a.model ∘ tape r) rep 72 (live r)
      init next 72 le_rfl (r.prompt+j-1) (positions r j hj).2.1
    obtain ⟨p,ev,e⟩ := head j hj _ u
    rw [e,Q4Ranking.same ev]
    rfl
  exact ⟨report,strict a r out report⟩

/--
id: F5842
from: [I0780, F5840, E05502]
keywords: [paired continuation, common report, bad event inclusion, stopping]

A wrong strict output with equal reports forces a false report in
each lane. This is a logical intersection only.
-/
theorem paired (a : Machine k) (r : Request) (x y : ℕ → Word)
    (same : ∀ j<r.response, x j=y j) (pass : accepts r x) (wrong : ¬claim a r) :
    (∃ j<r.response, x j≠predict a r j) ∧ (∃ j<r.response, y j≠predict a r j) := by
  have bad : ¬∀ j<r.response, x j=predict a r j :=
    fun h => wrong ((strict a r x h).mp pass)
  push Not at bad
  obtain ⟨j,hj,b⟩ := bad
  exact ⟨⟨j,hj,b⟩,⟨j,hj,by rwa [← same j hj]⟩⟩

end
end Akita.Q4Request
