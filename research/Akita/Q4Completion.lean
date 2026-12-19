import Akita.Q4Prediction

/-! I0814. The decompressor may need to run the verifier
before it can submit an expanded proof. Even its guard
addresses do not have to be given in advance. -/
namespace Akita.Q4Completion
open Q4Play Q4Untouched Finset Suffix
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048

inductive Verifier (A : Type)
  | stop (accept : Bool)
  | test (a : A) (f : Fin 4 → Verifier A)

variable {A Z : Type}
def valid : Verifier A → Table A → Prop
  | .stop b,_ => b=true
  | .test a f,x => x a=0 ∧ valid (f (x a)) x
def visits : Verifier A → Table A → Finset A
  | .stop _,_ => ∅
  | .test a f,x => insert a (visits (f (x a)) x)

/--
id: F6768
from: [I0814, E05777, F6603]
keywords: [adaptive verification, predicted pass, guard set, repeated read]

All tested pairs are zero on an accepting verification.
Substituting zero throughout that verification predicts
every guard address on this path.
-/
theorem dry (v : Verifier A) (x : Table A) (e : valid v x) :
    visits v 0=visits v x ∧ ∀ a ∈ visits v x, x a=0 := by
  induction v with
  | stop => exact ⟨rfl,fun a h => (notMem_empty a h).elim⟩
  | test a f ih =>
    obtain ⟨u,t⟩ := e
    rw [u] at t
    obtain ⟨h,p⟩ := ih _ t
    simp only [visits,u,Pi.zero_apply,h,true_and,mem_insert]
    rintro b (rfl|r)
    · exact u
    exact p _ r

inductive Author (A : Type)
  | finish (v : Verifier A)
  | ask (a : A) (f : Fin 4 → Author A)

def simulate : Author A → Run A
  | .finish v => .done (visits v 0)
  | .ask a f => .ask a (fun t => simulate (f t))

def check : Author A → Table A → Verifier A
  | .finish v,_ => v
  | .ask a f,x => check (f (x a)) x
def asked : Author A → Table A → Finset A
  | .finish _,_ => ∅
  | .ask a f,x => insert a (asked (f (x a)) x)

/--
id: F6769
from: [I0814, F6602, F6768]
keywords: [author queries, simulator, adaptive completion, independent pairs]

The first projection records only the author's visits.
Dry verification at the leaf uses no new query to these bits.
-/
theorem recorded (p : Author A) (x : Table A) :
    trace (simulate p) x=(asked p x,visits (check p x) 0) := by
  induction p with
  | finish => rfl
  | ask a f ih => rw [simulate,trace,ih,asked,check]

variable (p : Z → Author A)
def script (z : Z) := simulate (p z)
def run (x : Tape A Z) := check (p x.1) x.2
def passes (x : Tape A Z) := valid (run p x) x.2 ∧ 391≤(visits (run p x) x.2).card

/--
id: F6770
from: [I0814, F6768, F6769]
keywords: [guard positions, nested digest, successful tape]

A successful verification with enough distinct guards
supplies the forecast and the low bits for I0813.
-/
theorem forecast (x : Tape A Z) (e : passes p x) :
    391≤(eligible (script p) x).card ∧ ∀ a ∈ eligible (script p) x, x.2 a=0 := by
  obtain ⟨h,t⟩ := dry (run p x) _ e.1
  rw [eligible,script,recorded]
  change 391≤(visits (run p x) 0).card ∧ ∀ a ∈ visits (run p x) 0, x.2 a=0
  rw [h]
  exact ⟨e.2,t⟩

/--
id: F6771
from: [I0814, F6605, F6769, F6770]
keywords: [adaptive verifier, prover only budget, short successful simulation]

The short success term is unchanged by the verifier's
adaptively selecting checks after inspecting the proof.
-/
theorem small [Fintype Z] [Fintype A] (s : Finset (Tape A Z))
    (e : ∀ x ∈ s, passes p x ∧ (asked (p x.1) x.2).card<41) :
    bound (2^702) 1 s := by
  apply short (script p)
  intro x h
  obtain ⟨u,t⟩ := forecast p x (e x h).1
  exact ⟨u,by rw [seen,script,recorded];exact (e x h).2,t⟩

end
end Akita.Q4Completion
