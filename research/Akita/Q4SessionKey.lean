import Akita.Q4ChainKey

/-! I0816. Session digests refer to the direct input of
the terminal call. Its unused new state is not a predecessor.
The lane follows from the root of the expanded path. -/
namespace Akita.Q4SessionKey
open Q4Trail Q4Decoder Q4Composed Q4ChainKey Q4Digest

variable {C F D Y : Type} (h : Oracle C F D) (n : ℕ) (lead : Code h F Y)
variable (s t : Q4Exposure.State (Entry C F D) D)

def input : Code h (Entry C F D) (D × F) :=
  fixed (fun x => .push x.1 x.2)
    (fun u => match u with
      | .push d f => some (d,f)
      | _ => none)
    (fun _ => rfl)
    (by
      intro x y e
      cases x with
      | root | body => contradiction
      | push =>
        rw [← Option.some.inj e])

def session : Code h D (Path C F × Y) :=
  next (tree (.wrap 1 .raw)) (next (input h) (step h n lead))

def suffix (g : Shape) : Code h (D × Packed (Entry C F D) D g)
    ((Path C F × Y) × Body (Entry C F D) g) :=
  both (session h n lead) (tree g)

def terminal (x : Path C F × Y) : Entry C F D :=
  (input h).pack ((step h n lead).pack x)

/--
id: F6817
from: [I0816, F6757, F6808, F6809, F6812, F6814]
keywords: [session binding, suffix challenge, state chain, nested digest]

Record the terminal input under the separate digest of
that input. No entry for an unused next state is needed.
A first query for any nested suffix key is then covered by
one reservation over the entire query.
-/
theorem start (g : Shape) (x : Path C F × Y) (y : Body (Entry C F D) g)
    (r : (step h n lead).seen t.index x)
    (j : t.index 1 .raw (h 1 .raw (terminal h n lead x))=some (terminal h n lead x))
    (v : Q4Expansion.Recovered t.index h g y)
    (l : Q4Exposure.Later (mark (suffix h n lead g) s ((suffix h n lead g).pack (x,y))) t) :
    (suffix h n lead g).read s.index ((suffix h n lead g).pack (x,y))=.ok (x,y) :=
  forwarded _ _ _ _ ⟨⟨⟨j,trivial⟩,trivial,r⟩,v⟩ l

/--
id: F6818
from: [I0816, F6806, F6815, F6817]
keywords: [address separation, distinct lane, distinct chunk, session digest]

Valid and auxiliary histories that were actually decoded
cannot share a resolved address at two different compressed
keys. A chunk index or any other retained identifier is included.
-/
theorem separated {I X Z : Type} (c : Code h X Z) (p : Q4Expansion.Correct s.index h)
    (q : Q4Expansion.Correct t.index h) {x z : X × I} {u : Z × I}
    (e : (both c (plain I)).read s.index x=.ok u)
    (f : (both c (plain I)).read t.index z=.ok u) : x=z :=
  distinct _ p q e f

/--
id: F6819
from: [I0816, F6807, F6808, F6817]
keywords: [session classification, absorbing last call, prefix role]

The decision to record a session as opposed to a state can
use the first parse of the input, before the output is sampled.
It agrees with classification on any subsequent verified path.
-/
theorem role {R : Type} (kind : Path C F × Y → R) (x : Path C F × Y)
    (r : (step h n lead).seen t.index x)
    (l : Q4Exposure.Later (mark (step h n lead) s ((step h n lead).pack x)) t) :
    run ((step h n lead).read s.index ((step h n lead).pack x)) (fun z => .ok (kind z))
      =.ok (kind x) := by
  rw [forwarded _ _ _ _ r l]
  rfl

end Akita.Q4SessionKey
