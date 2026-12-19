import Akita.Q4Invocations

/-! I0816. A query can expand, stop at one selected ticket,
or be permanently invalid. The last case includes paths
longer than the public schedule. -/
namespace Akita.Q4Decoder
open Q4Digest Q4Expansion Q4Exposure
open scoped Classical
noncomputable section
variable {B D X Y Z : Type} {h : Q4Digest.Hash B D}
variable {a b : Index B D}

abbrev Read (D Y : Type) := Except (Option (Ticket D)) Y
def keeps (a b : Index B D) : Read D Y → Read D Y → Prop
  | .ok y, r => r=.ok y
  | .error none, r => r=.error none
  | .error (some t), r => Missing a t ∧ (Missing b t → r=.error (some t))

def run (r : Read D X) (f : X → Read D Y) : Read D Y :=
  match r with
  | .ok x => f x
  | .error k => .error k

/--
id: F6804
from: [I0816, F6752]
keywords: [dependent expansion, first missing ticket, permanent failure]

The second query is selected by the value of the first.
The whole parse needs at most one reservation.
-/
theorem follow {r t : Read D X} {f g : X → Read D Y} (e : keeps a b r t)
    (k : ∀ x, keeps a b (f x) (g x)) : keeps a b (run r f) (run t g) := by
  cases r with
  | ok x =>
    change t=.ok x at e
    rw [e]
    exact k x
  | error j =>
    cases j with
    | none =>
      change t=.error none at e
      rw [e]
      rfl
    | some u =>
      refine ⟨e.1,fun v => ?_⟩
      rw [e.2 v]
      rfl

/--
id: F6805
from: [I0816, F6804]
keywords: [query expansion, composition, intermediate input]

Only an expansion through both stages can produce a message.
-/
theorem through {r : Read D X} {f : X → Read D Y} {y : Y}
    (e : run r f=.ok y) : ∃ x, r=.ok x ∧ f x=.ok y := by
  cases r with
  | ok x => exact ⟨x,rfl,e⟩
  | error j => cases e

structure Code (h : Q4Digest.Hash B D) (X Y : Type) where
  pack : Y → X
  read : Index B D → X → Read D Y
  seen : Index B D → Y → Prop
  safe : ∀ {a b : Index B D}, Extends a b → ∀ x, keeps a b (read a x) (read b x)
  back : ∀ {a : Index B D}, Correct a h → ∀ x y, read a x=.ok y → pack y=x
  full : ∀ (a : Index B D) y, seen a y → read a (pack y)=.ok y

variable (c : Code h X Y) (s t : State B D)

def mark (x : X) : State B D :=
  match c.read s.index x with
  | .error (some k) => reserve s k
  | _ => s

/--
id: F6806
from: [I0816, F6756]
keywords: [expanded key, uniqueness, recompression]

Two different queries cannot map to one challenge address.
The dictionaries can be at different times.
-/
theorem distinct (p : Correct a h) (q : Correct b h) {x z : X} {y : Y}
    (e : c.read a x=.ok y) (f : c.read b z=.ok y) : x=z :=
  (c.back p _ _ e).symm.trans (c.back q _ _ f)

/--
id: F6807
from: [I0816, F6759, F6760, F6761, F6763, F6804]
keywords: [first exposure, sticky parse, abandoned prefix, iterative hash]

Every query, even one on an incomplete history, keeps
its answer classification up to a stop of the coupling.
-/
theorem same (x : X) (e : Later (mark c s x) t) :
    c.read t.index x=c.read s.index x := by
  have r : Extends s.index t.index := by
    unfold mark at e
    split at e <;> exact e.index
  have k := c.safe r x
  cases z : c.read s.index x with
  | ok y =>
    rw [z] at k
    exact k
  | error j =>
    rw [z] at k
    cases j with
    | none => exact k
    | some i =>
      rw [mark,z] at e
      exact k.2 (e.hold i (reserved s i).2 k.1)

/--
id: F6808
from: [I0816, F6757, F6763, F6807]
keywords: [verified transcript, expanded challenge, first query]

On a verified path every earlier use of a required key
already had the final complete history.
-/
theorem forwarded (y : Y) (v : c.seen t.index y)
    (e : Later (mark c s (c.pack y)) t) :
    c.read s.index (c.pack y)=.ok y :=
  (same c s t _ e).symm.trans (c.full _ _ v)

end
end Akita.Q4Decoder
