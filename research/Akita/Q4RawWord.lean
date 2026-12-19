import Akita.Q4SessionKey

/-! I0816. Exchange accepted raw digits with a prescribed
finite response. The excess raw tape and rejection words
remain unchanged and every digit displaced is saved. -/
namespace Akita.Q4RawWord
variable {A R : Type}
abbrev Raw (A R : Type) := List (A ⊕ R)

def mix : Raw A R → List A → Raw A R × List A
  | [], a => ([],a)
  | .inr r::l, a =>
    let z := mix l a
    (.inr r::z.1,z.2)
  | .inl x::l, [] => (.inl x::l,[])
  | .inl x::l, y::a =>
    let z := mix l a
    (.inl y::z.1,x::z.2)

/-- On a real raw prefix use the accepted symbols in order.
Fill just the still unread positions from the other tape. -/
def finish : Raw A R → List A → List A
  | [], a => a
  | .inr _::l, a => finish l a
  | .inl _::_, [] => []
  | .inl x::l, _::a => x::finish l a

def discard : A ⊕ R → Option R
  | .inl _ => none
  | .inr r => some r

variable (l : Raw A R) (a : List A)

/--
id: F6820
from: [I0816, E05795]
keywords: [raw sample, rejection tape, accepted field digits, unchanged lengths]

All raw positions and discarded values remain identifiable,
even if the raw prefix ends before the last accepted symbol.
-/
theorem shape : (mix l a).1.length=l.length ∧ (mix l a).2.length=a.length ∧
    (mix l a).1.map discard=l.map discard := by
  induction l generalizing a with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons x l ih =>
    cases x with
    | inr r =>
      obtain ⟨s,t,u⟩ := ih a
      simp only [mix,List.length_cons,s,t,List.map_cons,u,and_self]
    | inl x =>
      cases a with
      | nil => exact ⟨rfl,rfl,rfl⟩
      | cons y a =>
        obtain ⟨s,t,u⟩ := ih a
        simp only [mix,List.length_cons,s,t,List.map_cons,u,discard,and_self]

/--
id: F6821
from: [I0816, F6820]
keywords: [reversible exchange, rejection sampler, field coordinates]

The entire mapping is an involution. There is no conditional
independence assumption about the observations made by the prover.
-/
theorem twice : mix (mix l a).1 (mix l a).2=(l,a) := by
  induction l generalizing a with
  | nil => rfl
  | cons x l ih =>
    cases x with
    | inr => simp only [mix,ih]
    | inl x =>
      cases a with
      | nil => rfl
      | cons => simp only [mix,ih]

/--
id: F6822
from: [I0816, F6820, E05795]
keywords: [unobserved suffix, ideal field answer, exact recovery]

Completion using the exchanged tapes gives the entire
initial prescribed answer, even if no word was accepted.
-/
theorem result : finish (mix l a).1 (mix l a).2=a := by
  induction l generalizing a with
  | nil => rfl
  | cons x l ih =>
    cases x with
    | inr => exact ih a
    | inl x =>
      cases a with
      | nil => rfl
      | cons y a => exact congrArg (List.cons y) (ih a)

/--
id: F6823
from: [I0816, F6820, F6822]
keywords: [online generation, finite raw prefix, XOF, prefix consistency]

Appending fresh randomness never changes an exposed word.
-/
theorem first (t : Raw A R) : (mix (l++t) a).1.take l.length=(mix l a).1 := by
  induction l generalizing a with
  | nil => rfl
  | cons x l ih =>
    cases x with
    | inr r => exact congrArg (List.cons (.inr r)) (ih a)
    | inl x =>
      cases a with
      | nil => simp [mix]
      | cons y a => exact congrArg (List.cons (.inl y)) (ih a)

end Akita.Q4RawWord
