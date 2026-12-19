import Akita.Q4Program

/-! I0819. Compile a public protocol description to prefix policies. -/
namespace Akita.Q4Chronology
open Q4Program Q4Segment Q4Question Q4Answer
noncomputable section

abbrev Cell (m : Move) := m.A × m.M
abbrev Log (l : Script) := (i : Fin l.length) → Cell (l.get i)
abbrev Past (l : Script) (i : Fin l.length) :=
  (j : Fin l.length) → j.val < i.val → Cell (l.get j)
variable {X W S : Type} {l : Script} {m : Move}

def drop (z : Log (m::l)) : Log l := fun j => z j.succ
def before (z : Log l) (i : Fin l.length) : Past l i := fun j _ => z j
def tail {i : Fin l.length} (z : Past (m::l) i.succ) : Past l i :=
  fun j h => z j.succ (Nat.succ_lt_succ h)

def atStep (w : W) : {l : Script} → Flow W X l → (i : Fin l.length) →
    Past l i → Test (l.get i).A (l.get i).fee
  | _, .stop _, i => Fin.elim0 i
  | _, .gate _ p, i => atStep w p i
  | m::l, .step t k, i => Fin.cases (motive:=fun j => Past (m::l) j →
      Test (List.get (m::l) j).A (List.get (m::l) j).fee)
    (fun _ => t w)
    (fun j z =>
      let a := z 0 (Nat.zero_lt_succ j.val)
      atStep w (k a.1 a.2) j (tail z)) i

def accepts : {l : Script} → Flow W X l → Log l → X → Prop
  | _, .stop x, _, y => y=x
  | _, .gate c p, z, y => c ∧ accepts p z y
  | _, .step _ k, z, y => accepts (k (z 0).1 (z 0).2) (drop z) y

def records (w : W) (b : Book) (p : Flow W X l) (z : Log l) :=
  ∀ i q x, (atStep w p i (before z i)).notes (z i).1 q x → b q x

/--
id: F6876
from: [I0819, F6872, F6875]
keywords: [typed transcript, complete prefix, deterministic acceptance, previous events]

Replay follows from acceptance without any assumption on the
candidate or the questions. At each step the policy can read
exactly the past of that step.
-/
theorem replay {w : W} {b : Book} {p : Flow W X l} {z : Log l} {y : X}
    (a : accepts p z y) (r : records w b p z) : Gives b w p y := by
  induction p with
  | stop _ => exact a
  | gate c p ih => exact ⟨a.1,ih a.2 (fun i => r i)⟩
  | step t k ih =>
    refine ⟨(z 0).1,(z 0).2,r 0,ih _ _ (z:=drop z) a ?_⟩
    intro i
    exact r i.succ

def fmt (S : Type) (l : Script) (h : 0<l.length) : Format :=
  ⟨S,l.length,h,fun i => (l.get i).A,fun i => (l.get i).finite,
   fun i => (l.get i).M,fun i => (l.get i).fee,fun i => (l.get i).cap⟩
variable (h : 0<l.length) (g : S → W → Prop) (f : S → Flow W X l)
def policy : Policy (fmt S l h) W :=
  ⟨g,fun i z w => atStep w (f z.1) i z.2⟩

/--
id: F6877
from: [I0819, F6568, F6876]
keywords: [conditional segment, typed question, every candidate, actual record]

The segment book contains all the annotations required for the
public computation on this transcript, for every candidate.
-/
theorem segment (v : Q4Segment.Path (fmt S l h)) (w : W) {y : X}
    (a : accepts (f v.start) v.log y) :
    Gives (book (policy h g f) v w) w (f v.start) y :=
  replay a (fun i _ _ t => ⟨i,t⟩)

/--
id: F6878
from: [I0819, F6572, F6844, F6877]
keywords: [clean terminal path, application condition, policy]

Discharge the terminal condition using only a theorem on the
structured replay. No chronology is required from the caller.
-/
theorem finish (v : Q4Segment.Path (fmt S l h)) (w : W) {y : X}
    (a : accepts (f v.start) v.log y)
    (ok : ∀ b, Safe b → Gives b w (f v.start) y → g v.start w) :
    ¬ D (policy h g f) v w l.length :=
  Q4Segment.finish _ _ _ (fun safe => ok _ safe (segment h g f v w a))

end
end Akita.Q4Chronology
