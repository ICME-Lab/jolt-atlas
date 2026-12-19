import Akita.Q4SoundReport

/-! I0814. A fixed typed grammar. A dictionary stores one
direct input per known digest. Expansion follows the grammar,
without searching over missing preimages. -/
namespace Akita.Q4Digest

inductive Shape
  | raw
  | pair (s t : Shape)
  | wrap (name : ℕ) (s : Shape)

def Body (B : Type) : Shape → Type
  | .raw => B
  | .pair s t => Body B s × Body B t
  | .wrap _ s => Body B s

def Packed (B D : Type) : Shape → Type
  | .raw => B
  | .pair s t => Packed B D s × Packed B D t
  | .wrap _ _ => D

abbrev Ticket (D : Type) := ℕ × Shape × D
abbrev Index (B D : Type) := ℕ → (s : Shape) → D → Option (Packed B D s)
abbrev Hash (B D : Type) := ℕ → (s : Shape) → Packed B D s → D
variable {B D : Type} (a b : Index B D)
def Extends := ∀ t s d u, a t s d=some u → b t s d=some u
def Missing (k : Ticket D) := a k.1 k.2.1 k.2.2=none

def expand : (s : Shape) → Packed B D s → Except (Ticket D) (Body B s)
  | .raw, x => .ok x
  | .pair s t, x =>
    match expand s x.1 with
    | .error k => .error k
    | .ok l =>
      match expand t x.2 with
      | .error k => .error k
      | .ok r => .ok (l,r)
  | .wrap i s, d =>
    match a i s d with
    | none => .error (i,s,d)
    | some u => expand s u

def Preserved {C : Type} : Except (Ticket D) C → Except (Ticket D) C → Prop
  | .error k, r => Missing a k ∧ (Missing b k → r=.error k)
  | .ok u, r => r=.ok u

/--
id: F6752
from: [I0814, E05778]
keywords: [nested digest, selected preimage, partial expansion, recursive parsing]

Successful expansion is permanent. Otherwise the selected
digest is missing now and, as long as it remains missing,
the expansion still selects exactly that digest.
-/
theorem preserve (h : Extends a b) (s : Shape) (x : Packed B D s) :
    Preserved a b (expand a s x) (expand b s x) := by
  induction s with
  | raw => rfl
  | wrap i s ih =>
    rw [expand,expand]
    cases e : a i s x with
    | none =>
      refine ⟨e,fun f => ?_⟩
      change b i s x=none at f
      rw [f]
    | some u =>
      rw [h _ _ _ _ e]
      exact ih u
  | pair s t l r =>
    have v := l x.1
    rw [expand,expand]
    cases e : expand a s x.1 with
    | error k =>
      rw [e] at v
      refine ⟨v.1,fun f => ?_⟩
      rw [v.2 f]
    | ok y =>
      rw [e] at v
      change expand b s x.1=.ok y at v
      rw [v]
      have w := r x.2
      cases f : expand a t x.2 with
      | error k =>
        rw [f] at w
        refine ⟨w.1,fun u => ?_⟩
        rw [w.2 u]
      | ok z =>
        rw [f] at w
        change expand b t x.2=.ok z at w
        rw [w]
        rfl

/--
id: F6753
from: [I0814, F6752]
keywords: [unresolved query, one prediction, arbitrary fanout, later opening]

The selected digest must have been supplied in the interval
if an address which failed expansion now succeeds.
-/
theorem prediction (h : Extends a b) {s : Shape} {x : Packed B D s}
    {k : Ticket D} {u : Body B s} (old : expand a s x=.error k)
    (now : expand b s x=.ok u) : Missing a k ∧ ¬Missing b k := by
  have v := preserve a b h s x
  rw [old,now] at v
  exact ⟨v.1,fun e => by have := v.2 e;contradiction⟩

/--
id: F6754
from: [I0814, F6752]
keywords: [stable key, deterministic expansion, earlier query]

The entire answer address stays fixed on every extension
of the dictionary including extensions outside this parse.
-/
theorem fixed (h : Extends a b) {s : Shape} {x : Packed B D s} {u : Body B s}
    (old : expand a s x=.ok u) : expand b s x=.ok u := by
  have v := preserve a b h s x
  rw [old] at v
  exact v

end Akita.Q4Digest
