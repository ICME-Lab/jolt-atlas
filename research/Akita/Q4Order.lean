import Akita.Q4FractionFlow

/-! I0819. A fixed sequence of independent public computations.
Messages at a later step may still be adaptive. -/
namespace Akita.Q4Order
open Q4Program Q4Question
noncomputable section
variable {W : Type} {b : Book} {w : W}

def both {X : Bool → Type} {l : Bool → Script}
    (p : (i : Bool) → Flow W (X i) (l i)) :
    Flow W ((i : Bool) → X i) (l false ++ l true) :=
  bind (p false) fun x => liftOut (fun y => Bool.rec (motive:=X) x y) (p true)

/--
id: F6891
from: [I0819, F6872, F6873]
keywords: [two walks, ordered posting, dependent results]

A pair exposes both transcripts using the same book.
-/
theorem pair {X : Bool → Type} {l : Bool → Script}
    {p : (i : Bool) → Flow W (X i) (l i)} {y : (i : Bool) → X i}
    (r : Gives b w (both p) y) (i : Bool) : Gives b w (p i) (y i) := by
  obtain ⟨u,h,t⟩ := cut r
  obtain ⟨v,q,rfl⟩ := output t
  cases i
  · exact h
  exact q

def list : (n : ℕ) → (Fin n → Script) → Script
  | 0, _ => []
  | n+1, l => l 0 ++ list n (fun i => l i.succ)

def series : (n : ℕ) → {X : Fin n → Type} → {l : Fin n → Script} →
    ((i : Fin n) → Flow W (X i) (l i)) → Flow W ((i : Fin n) → X i) (list n l)
  | 0, _, _, _ => .stop (fun i => Fin.elim0 i)
  | n+1, X, _, p =>
    bind (p 0) fun x => liftOut (fun y => (Fin.cons x y : (i : Fin (n+1)) → X i))
      (series n (fun i => p i.succ))

/--
id: F6892
from: [I0819, F6872, F6873, F6891]
keywords: [ordered family, different depths, one book]

Every indexed public result has the annotations of its program
in the same complete transcript.
-/
theorem each {n : ℕ} {X : Fin n → Type} {l : Fin n → Script}
    {p : (i : Fin n) → Flow W (X i) (l i)} {y : (i : Fin n) → X i}
    (r : Gives b w (series n p) y) (i : Fin n) : Gives b w (p i) (y i) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [series] at r
    obtain ⟨u,h,t⟩ := cut r
    obtain ⟨v,q,rfl⟩ := output t
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [Fin.cons_zero]
      exact h
    rw [Fin.cons_succ]
    exact ih q j

/--
id: F6893
from: [I0819, F6871, F6892]
keywords: [ordered fees, address sum, heterogeneous sequence]

The family price is the sum for the actual index set.
-/
theorem debit (n : ℕ) (l : Fin n → Script) :
    bill (list n l)=∑ i, bill (l i) := by
  induction n with
  | zero => simp [list,bill]
  | succ n ih =>
    rw [list,Q4Program.add,ih,Fin.sum_univ_succ]

end
end Akita.Q4Order
