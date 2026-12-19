import Akita.Q4Decoder

/-! I0816. Deterministic parses, prior digest templates
and a running state may share one reverse table. -/
namespace Akita.Q4Composed
open Q4Digest Q4Decoder Q4Expansion
variable {B D X Y Z U V : Type} {h : Q4Digest.Hash B D}

def fixed (f : Y → X) (g : X → Option Y)
    (l : ∀ y, g (f y)=some y) (r : ∀ x y, g x=some y → f y=x) : Code h X Y where
  pack := f
  read _ x := match g x with
    | none => .error none
    | some y => .ok y
  seen _ _ := True
  safe _ x := by cases g x <;> rfl
  back _ x y e := by
    cases u : g x with
    | none => rw [u] at e;contradiction
    | some t =>
      rw [u] at e
      exact r x y (by rw [u,Except.ok.inj e])
  full _ y _ := by rw [l]

def plain (X : Type) : Code h X X := fixed id some (fun _ => rfl) (fun _ _ e => (Option.some.inj e).symm)

def lift (r : Except (Ticket D) Y) : Q4Decoder.Read D Y :=
  match r with
  | .error k => .error (some k)
  | .ok y => .ok y

def tree (s : Shape) : Code h (Packed B D s) (Body B s) where
  pack := compress h s
  read a x := lift (expand a s x)
  seen a y := Recovered a h s y
  safe := by
    intro a b l x
    have j := preserve a b l s x
    cases u : expand a s x with
    | ok y =>
      rw [u] at j
      change expand b s x=.ok y at j
      rw [j]
      rfl
    | error k =>
      rw [u] at j
      refine ⟨j.1,fun e => ?_⟩
      rw [j.2 e]
      rfl
  back := by
    intro a c x y e
    apply inverse a h c s x y
    unfold lift at e
    split at e
    · contradiction
    · rename_i z u
      rw [u,Except.ok.inj e]
  full a y v := by rw [complete a h s y v];rfl

def next (p : Code h X Y) (q : Code h Y Z) : Code h X Z where
  pack z := p.pack (q.pack z)
  read a x := run (p.read a x) (q.read a)
  seen a z := p.seen a (q.pack z) ∧ q.seen a z
  safe l x := follow (p.safe l x) (q.safe l)
  back c x z e := by
    obtain ⟨y,r,t⟩ := through e
    rw [q.back c y z t,p.back c x y r]
  full a z v := by rw [p.full a _ v.1];exact q.full a z v.2

def both (p : Code h X Y) (q : Code h U V) : Code h (X × U) (Y × V) where
  pack y := (p.pack y.1,q.pack y.2)
  read a x := run (p.read a x.1) fun y => run (q.read a x.2) fun v => .ok (y,v)
  seen a y := p.seen a y.1 ∧ q.seen a y.2
  safe l x := follow (p.safe l x.1) fun _ => follow (q.safe l x.2) fun _ => rfl
  back c x y e := by
    obtain ⟨z,r,t⟩ := through e
    obtain ⟨v,w,f⟩ := through t
    rw [← Except.ok.inj f]
    exact Prod.ext (p.back c _ _ r) (q.back c _ _ w)
  full a y v := by rw [p.full a _ v.1,q.full a _ v.2];rfl

/--
id: F6809
from: [I0816, F6752, F6755, F6757, F6804, F6805, F6808]
keywords: [address composition, digest tree, application history, one reservation]

The second expansion does not need to be performed when
the first fails. Arbitrarily many subparses compose before
the first-query argument is applied.
-/
theorem two (p : Code h X Y) (q : Code h Y Z) (s t : Q4Exposure.State B D)
    (z : Z) (u : p.seen t.index (q.pack z)) (v : q.seen t.index z)
    (l : Q4Exposure.Later (mark (next p q) s (p.pack (q.pack z))) t) :
    p.read s.index (p.pack (q.pack z))=.ok (q.pack z) ∧ q.read s.index (q.pack z)=.ok z := by
  have w := Q4Decoder.forwarded (next p q) s t z ⟨u,v⟩ l
  have f : Extends s.index t.index := by
    unfold mark at l
    split at l <;> exact l.index
  obtain ⟨y,r,e⟩ := through (show run (p.read s.index (p.pack (q.pack z))) (q.read s.index)=.ok z from w)
  have k := p.safe f (p.pack (q.pack z))
  rw [r,p.full _ _ u] at k
  change Except.ok (ε:=Option (Ticket D)) (q.pack z)=.ok y at k
  rw [← Except.ok.inj k] at r e
  exact ⟨r,e⟩

end Akita.Q4Composed
