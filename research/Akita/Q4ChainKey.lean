import Akita.Q4Trail

/-! I0816. Expand a state plus a frame, or a state followed by
a bulk index, to the same chronological message convention.
Only the oldest frame has to open a seal. -/
namespace Akita.Q4ChainKey
open Q4Trail Q4Decoder Q4Composed
variable {C F D Y : Type} (h : Oracle C F D)
abbrev Key (C F : Type) := Path C F × F

def list (x : Key C F) := x.2 :: x.1.2

def flip (x : Key C F) : Key C F :=
  match (list x).reverse with
  | [] => x
  | f::l => ((x.1.1,l),f)

/--
id: F6813
from: [I0816, F6812]
keywords: [frame order, first seal, nonempty path, reversible parse]

Exchange the distinguished frame at the newest end with
the oldest frame. The rest of the path is reversed too.
-/
theorem order (x : Key C F) : list (flip x)=(list x).reverse ∧ (flip x).1.1=x.1.1 := by
  unfold flip
  cases e : (list x).reverse with
  | nil => simp [list] at e
  | cons f l => exact ⟨rfl,rfl⟩

/--
id: F6814
from: [I0816, F6813]
keywords: [first frame, last frame, reverse history]

No type marker inside later variable length frames is required.
-/
theorem twice (x : Key C F) : flip (flip x)=x := by
  have a := (order (flip x)).1
  rw [(order x).1,List.reverse_reverse] at a
  have b := (order (flip x)).2.trans (order x).2
  obtain ⟨p,q⟩ := List.cons.inj a
  exact Prod.ext (Prod.ext b q) p

def swapEnds : Code h (Key C F) (Key C F) :=
  fixed flip (some ∘ flip) (fun x => congrArg some (twice x))
    (fun x y e => by rw [← Option.some.inj e];exact twice x)

def splitEnd : Code h (Path C F) (Key C F) :=
  fixed (fun y => (y.1.1,list y))
    (fun x => match x.2 with
      | [] => none
      | f::l => some ((x.1,l),f))
    (fun _ => rfl)
    (by
      rintro ⟨c,l⟩ y e
      cases l with
      | nil => contradiction
      | cons f l =>
        rw [← Option.some.inj e]
        rfl)

variable (n : ℕ) (lead : Code h F Y)

/-- State before an ordinary or guarded call, plus the raw
frame including its count, work nonce or message. -/
def step : Code h (D × F) (Path C F × Y) :=
  next (both (history h n) (plain F)) (next (swapEnds h) (both (plain _) lead))

/-- State after an ordinary call, before reading a chunk of
the associated vector. -/
def bulk : Code h D (Path C F × Y) :=
  next (history h n) (next (splitEnd h) (next (swapEnds h) (both (plain _) lead)))

/--
id: F6815
from: [I0816, F6809, F6812, F6814]
keywords: [bulk output, indexed access, stateful oracle, same address]

The digest of the direct step input is the exact state
used to read later chunks of the same logical answer.
-/
theorem after (x : Path C F × Y) :
    (bulk h n lead).pack x=h 0 .raw (.push ((step h n lead).pack x).1
      ((step h n lead).pack x).2) := rfl

variable (s t : Q4Exposure.State (Entry C F D) D)

/--
id: F6816
from: [I0816, F6808, F6810, F6811, F6812, F6815]
keywords: [partial vector exposure, parent state, challenge reservation]

A query of an eventual bulk state could only have been
forwarded to the very same history as the step key. This
holds even if the step did not expose a field value.
-/
theorem chunks (x : Path C F × Y)
    (e : (bulk h n lead).seen t.index x)
    (l : Q4Exposure.Later (mark (bulk h n lead) s ((bulk h n lead).pack x)) t) :
    (bulk h n lead).read s.index (h 0 .raw (.push ((step h n lead).pack x).1
      ((step h n lead).pack x).2))=.ok x :=
  forwarded _ s t x e l

end Akita.Q4ChainKey
