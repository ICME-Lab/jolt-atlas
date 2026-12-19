import Akita.Q4Composed

/-! I0816. State digests for roots and subsequent actions all
enter the same reverse table. A frame includes the operation
and its public framing. The newest frame is first. -/
namespace Akita.Q4Trail
open Q4Decoder Q4Digest Q4Expansion

inductive Entry (C F D : Type) where
  | root (ctx : C)
  | push (prev : D) (frame : F)
  | body (data : F)

abbrev Book (C F D : Type) := Index (Entry C F D) D
abbrev Oracle (C F D : Type) := Q4Digest.Hash (Entry C F D) D
abbrev Path (C F : Type) := C × List F

variable {C F D : Type}
variable (h : Oracle C F D) (a b : Book C F D)

def state (c : C) : List F → D
  | [] => h 0 .raw (.root c)
  | f::l => h 0 .raw (.push (state c l) f)

def logged (c : C) : List F → Prop
  | [] => a 0 .raw (state h c [])=some (.root c)
  | f::l => a 0 .raw (state h c (f::l))=some (.push (state h c l) f) ∧ logged c l

def unroll : ℕ → D → Q4Decoder.Read D (Path C F)
  | 0, _ => .error none
  | n+1, d =>
    match (a 0 .raw d : Option (Entry C F D)) with
    | none => .error (some (0,.raw,d))
    | some (.body _) => .error none
    | some (.root c) => .ok (c,[])
    | some (.push p f) => run (unroll n p) fun y => .ok (y.1,f::y.2)

/--
id: F6810
from: [I0816, F6804]
keywords: [stateful transcript, predecessor, history limit, one ticket]

Reading up to the public depth is sufficient even when
queried states do not declare a stage. Cycles can simply
exhaust the depth.
-/
theorem stable (w : Extends a b) (n : ℕ) (d : D) :
    keeps a b (unroll a n d) (unroll b n d) := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih =>
    rw [unroll,unroll]
    cases u : a 0 .raw d with
    | none =>
      refine ⟨u,fun t => ?_⟩
      change b 0 .raw d=none at t
      rw [t]
    | some x =>
      rw [w _ _ _ _ u]
      cases (show Entry C F D from x) with
      | root | body => rfl
      | push p _ => exact follow (ih p) fun _ => rfl

/--
id: F6811
from: [I0816, F6805]
keywords: [predecessor, state digest, deterministic recompression, length]

The resolved history produces the supplied state and
has fewer frames than the depth limit, including its root lookup.
-/
theorem back (w : Correct a h) (n : ℕ) (d : D) (y : Path C F)
    (r : unroll a n d=.ok y) : state h y.1 y.2=d ∧ y.2.length<n := by
  induction n generalizing d y with
  | zero => cases r
  | succ n ih =>
    rw [unroll] at r
    cases u : a 0 .raw d with
    | none => rw [u] at r;contradiction
    | some x =>
      rw [u] at r
      change Entry C F D at x
      cases x with
      | body => contradiction
      | root c =>
        rw [← Except.ok.inj r]
        exact ⟨w _ _ _ _ u,Nat.succ_pos _⟩
      | push p f =>
        obtain ⟨v,e,t⟩ := through r
        have j := ih p v e
        rw [← Except.ok.inj t]
        refine ⟨?_,Nat.succ_lt_succ j.2⟩
        change state h v.1 (f::v.2)=d
        rw [state,j.1]
        exact w _ _ _ _ u

/--
id: F6812
from: [I0816, F6810, F6811]
keywords: [logged history, complete expansion, verification, lane]

Recording the direct inputs along a bounded verification
path suffices for the reverse parse to identify its root
and every frame in order.
-/
theorem full (n : ℕ) (c : C) (l : List F) (r : logged h a c l)
    (m : l.length<n) : unroll a n (state h c l)=.ok (c,l) := by
  induction l generalizing n with
  | nil =>
    cases n with
    | zero => cases m
    | succ => rw [unroll,r]
  | cons f l ih =>
    cases n with
    | zero => cases m
    | succ n =>
      rw [unroll,r.1]
      dsimp only
      rw [ih n r.2 (Nat.lt_of_succ_lt_succ m)]
      rfl

def history (n : ℕ) : Code h D (Path C F) where
  pack y := state h y.1 y.2
  read a := unroll a n
  seen a y := logged h a y.1 y.2 ∧ y.2.length<n
  safe := fun {_ _} e => stable _ _ e n
  back := fun {_} w d y t => (back h _ w n d y t).1
  full _ _ e := full _ _ _ _ _ e.1 e.2

end Akita.Q4Trail
