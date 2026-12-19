import Akita.Q4Digest

/-! I0814. Use the same deterministic digest tables for all
prover queries and verification, including indexed coordinates. -/
namespace Akita.Q4Expansion
open Q4Digest
variable {B D : Type} (a : Index B D) (h : Q4Digest.Hash B D)

def compress : (s : Shape) → Body B s → Packed B D s
  | .raw, x => x
  | .pair s t, x => (compress s x.1,compress t x.2)
  | .wrap i s, x => h i s (compress s x)

def Correct := ∀ i s d x, a i s d=some x → h i s x=d
def Recovered : (s : Shape) → Body B s → Prop
  | .raw, _ => True
  | .pair s t, x => Recovered s x.1 ∧ Recovered t x.2
  | .wrap i s, x => a i s (h i s (compress h s x))=some (compress h s x) ∧ Recovered s x

/--
id: F6755
from: [I0814, F6752]
keywords: [deterministic compression, resolved key, recompression]

The reverse direction requires only that every recorded
preimage was actually observed under this digest.
-/
theorem inverse (c : Correct a h) (s : Shape) (x : Packed B D s) (u : Body B s)
    (e : expand a s x=.ok u) : compress h s u=x := by
  induction s with
  | raw => exact (Except.ok.inj e).symm
  | wrap i s ih =>
    rw [expand] at e
    cases f : a i s x with
    | none => rw [f] at e;contradiction
    | some y =>
      rw [f] at e
      rw [compress,ih y u e]
      exact c _ _ _ _ f
  | pair s t l r =>
    rw [expand] at e
    cases f : expand a s x.1 with
    | error => rw [f] at e;contradiction
    | ok y =>
      rw [f] at e
      cases g : expand a t x.2 with
      | error => rw [g] at e;contradiction
      | ok z =>
        rw [g] at e
        have eq : (y,z)=u := Except.ok.inj e
        subst u
        exact Prod.ext (l x.1 y f) (r x.2 z g)

/--
id: F6756
from: [I0814, F6754, F6755]
keywords: [forwarded queries, no alias, random oracle, injective expansion]

Two queries can be forwarded to the same expanded key only
when their compressed keys already agreed.
-/
theorem unique (c : Correct a h) {s : Shape} {x y : Packed B D s} {u : Body B s}
    (e : expand a s x=.ok u) (f : expand a s y=.ok u) : x=y :=
  (inverse a h c s x u e).symm.trans (inverse a h c s y u f)

/--
id: F6757
from: [I0814, F6753, F6755]
keywords: [verifier recomputation, expanded acceptance, full proof]

After verification has recovered every hashed message,
expansion agrees with the uncompressed proof.
-/
theorem complete (s : Shape) (u : Body B s) (e : Recovered a h s u) :
    expand a s (compress h s u)=.ok u := by
  induction s with
  | raw => rfl
  | wrap i s ih =>
    rw [compress,expand,e.1]
    exact ih u e.2
  | pair s t l r =>
    simp only [compress,expand,l _ e.1,r _ e.2]
    rfl

/--
id: F6758
from: [I0814, F6753, F6754, F6757]
keywords: [first challenge query, digest transfer, no retrospective opening]

For a key of a later verified proof, the earlier query was
already forwarded or the single selected ticket has been filled.
-/
theorem first {b : Index B D} (j : Extends b a) (s : Shape) (u : Body B s)
    (r : Recovered a h s u) :
    expand b s (compress h s u)=.ok u ∨
      ∃ d, expand b s (compress h s u)=.error d ∧ Missing b d ∧ ¬Missing a d := by
  have now := complete a h s u r
  cases e : expand b s (compress h s u) with
  | error d => exact .inr ⟨d,rfl,prediction b a j e now⟩
  | ok t => exact .inl ((fixed b a j e).symm.trans now)

end Akita.Q4Expansion
