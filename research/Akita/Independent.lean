import Akita.LongReply

/-! The next prediction and a full continuation are distinct statements.
One condition for avoiding shared proof transcripts is to share only an
invariant state and refresh the rest of the prover for each request. -/
namespace Akita.Independent
open Causal Stopped

variable {X Y R P S : Type*}

/--
id: F0598
from: [I0138, F0212]
keywords: [independent requests, causal inference, next token]

A single step uses all 1024 prompt positions and leaves the token after the prompt unconstrained in the initial array.
-/
theorem nextClaim (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y)
    (ids initial : ℕ → Y) (hp : ∀ i < 1024, initial i = ids i) :
    pick (forward step (embed ∘ ids) 28 1023) = ids 1024 ↔
    ∀ i < 1025, generate step embed pick 1024 28 initial 1 i = ids i := by
  change _ ↔ ∀ i < 1024+1, _
  rw [← batch _ _ _ _ _ _ _ _ (by decide) hp]
  constructor
  · intro h j hj
    have e : j = 0 := by omega
    subst j
    exact h
  · exact fun h => h 0 (by decide)

/--
id: F0599
from: [I0138, F0499]
keywords: [independent requests, causal inference, last prediction]

A verified causal sequence of 1001 predictions forces the last prediction when the previous predictions become part of the prompt.
-/
theorem restrictLast (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y)
    (ids initial : ℕ → Y) (hp : ∀ i < 24, initial i = ids i)
    (ok : ∀ i < 1025, generate step embed pick 24 28 initial 1001 i = ids i) :
    pick (forward step (embed ∘ ids) 28 1023) = ids 1024 :=
  (LongReply.fixedRows step embed pick initial ids hp).mpr ok 1000 (by decide)

/--
id: F0600
from: [I0138, F0188, F0499, F0598]
keywords: [independent requests, causal inference, prompt boundary]

A 1024-token prompt may already contain an incorrect earlier reply token even if the next prediction is correct.
-/
theorem outsideClaim :
    ∃ step : ℕ → Layer ℕ, ∃ ids : ℕ → ℕ,
    (∀ i < 1025, generate step id (fun _ => 1) 1024 28 ids 1 i = ids i) ∧
    ¬(∀ i < 1025, generate step id (fun _ => 1) 24 28 ids 1001 i = ids i) := by
  let step : ℕ → Layer ℕ := fun _ _ _ => 0
  let ids : ℕ → ℕ := fun i => if i = 24 then 2 else 1
  refine ⟨step,ids,(nextClaim step id (fun _ => 1) ids ids (fun _ _ => rfl)).mp rfl,?_⟩
  intro h
  have bad := (LongReply.fixedRows step id (fun _ => 1) ids ids (fun _ _ => rfl)).mpr h 0
    (by decide)
  exact (by decide : (1:ℕ) ≠ 2) bad

def session (prove : S → R → S × P) (s : S) : List R → S × List P
  | [] => (s,[])
  | r :: rest =>
    let out := prove s r
    let tail := session prove out.1 rest
    (tail.1,out.2 :: tail.2)

/--
id: F0601
from: [I0138]
keywords: [independent requests, causal inference, resident state]

A fixed-state invariant and fresh per-request equivalence imply independence of all outputs from the surrounding jobs.
-/
theorem reusable (ok : S → Prop) (prove : S → R → S × P) (cold : R → P)
    (kept : ∀ s r, ok s → ok (prove s r).1)
    (fresh : ∀ s r, ok s → (prove s r).2 = cold r)
    (jobs : List R) (init : S) (good : ok init) :
    ok (session prove init jobs).1 ∧
      (session prove init jobs).2 = jobs.map cold := by
  induction jobs generalizing init with
  | nil => exact ⟨good,rfl⟩
  | cons h t ih =>
    obtain ⟨a,b⟩ := ih _ (kept init h good)
    exact ⟨a,congrArg₂ List.cons (fresh init h good) b⟩

/--
id: F0602
from: [I0138]
keywords: [independent requests, causal inference, setup cost]

For an additive cost charged only once per service, omitting repeated setup saves exactly one charge per subsequent request.
-/
theorem setupSaving (setup : ℕ) (other : R → ℕ) (first : R) (jobs : List R) :
    ((first :: jobs).map (fun r => setup + other r)).sum =
    setup + ((first :: jobs).map other).sum + jobs.length * setup := by
  have cost (xs : List R) : (xs.map (fun r => setup + other r)).sum =
      (xs.map other).sum + xs.length * setup := by
    induction xs with
    | nil => simp
    | cons x l ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons,ih,Nat.add_mul,one_mul]
      omega
  rw [cost,List.length_cons,Nat.add_mul,one_mul]
  omega

def planes (r : ℕ) := 28*42*1024 + 149*9*r
def slabs (r : ℕ) := (planes r+16383)/16384

/--
id: F0603
from: [I0138]
keywords: [independent requests, causal inference, head length]

The change in head length removes exactly 82 packed slabs and a thousand vocabulary projections at this shape.
-/
theorem sameBody :
    planes 1 = 1205565 ∧ slabs 1 = 74 ∧ slabs 128 = 84 ∧ slabs 1001 = 156 ∧
    74 + 38*3 = (188:ℕ) ∧
    (slabs 1001 - slabs 1)*6291456 = 515899392 ∧
    1024*151936*(1001-1) = (155582464000:ℕ) := by decide

end Akita.Independent
