import Akita.Q4LayerFlow

/-! I0819. Product trees of arbitrary depth with a fixed leaf order. -/
namespace Akita.Q4ProductFlow
open Q4Field Q4Question Q4Program Q4Siblings Q4Interval RowCheck EntryPrices Suffix
open Q4Path (reduce)
open scoped Q4Field
noncomputable section
variable {W I : Type} {b : Book} {w : W} {n k : ℕ}

def width : ℕ → ℕ → ℕ
  | n, 0 => n+1
  | n, k+1 => width (n+1) k

structure End (m : ℕ) where
  x : V E m
  line : E

def script : ℕ → ℕ → Script
  | _, 0 => [draw E 1]
  | n, k+1 => Q4LayerFlow.script n ++ (post (Sides E) :: script (n+1) k)

def run (e : W → I → E) (p : ℕ → I) : (n k : ℕ) → V E n → Sides E →
    Flow W (End (width n k)) (script n k)
  | n, 0, s, u =>
    ask 1 (fun w => u=read (e w ∘ p ∘ nat) s)
      (fun w i => Mixed i u=project (e w ∘ p ∘ nat) (Fin.cons i s)) fun c =>
      .stop ⟨(Fin.cons c s : V E (n+1)),Mixed c u⟩
  | n, k+1, s, u =>
    bind (Q4LayerFlow.layer (fun w => operand (reduce (e w) (forest (n+2) k p))) s u)
      fun y => send fun v : Sides E =>
        .gate (y.l=y.h*(v false*v true)) (run e p (n+1) k y.x v)

def count (e : W → I → E) (p : ℕ → I) (k : ℕ) (z : Scalar E 6) :
    Flow W (End (width 5 k)) (draw (V E 5) 5 :: script 5 k) :=
  ask 5 (fun w => z=reduce (e w) (forest 6 k p))
    (fun w i => read z i=read (reduce (e w) (forest 6 k p)) i)
    fun s => run e p 5 k s (read z s)

/--
id: F6885
from: [I0819, F6268, F6269, F6521, F6872, F6874, F6875, F6883]
keywords: [product layers, leaf order, chronological book, line test]

The leaf address is the ordered interval index. Each pair of
children is checked against the public terminal scalars before
the next layer. No test uses the future end of the walk.
-/
theorem path {e : W → I → E} {p : ℕ → I} {s : V E n} {u : Sides E}
    {y : End (width n k)} (r : Gives b w (run e p n k s u) y) :
    Q4ProductWalk.Path b (e w) n (forest (n+1) k p) s u (p ∘ nat) y.x y.line := by
  induction k generalizing n u with
  | zero =>
    rw [run] at r
    obtain ⟨c,t,h⟩ := asked r
    change y=⟨Fin.cons c s,Mixed c u⟩ at h
    subst y
    rw [(first (n:=n+1) p 0).2]
    exact .last (p ∘ nat) s u c t
  | succ k ih =>
    rw [run] at r
    obtain ⟨a,ha,t⟩ := cut r
    obtain ⟨v,h⟩ := sent t
    have layer := Q4LayerFlow.ran ha
    have next := ih h.2
    rw [← growOne]
    exact .up _ s u v a.x a.l a.h layer h.1 next

/--
id: F6886
from: [I0819, F6523, F6875, F6885]
keywords: [count tree, five high coordinates, original roots, ordered descent]

The count roots precede one split. Its two projected values
supply the public inputs of the descent.
-/
theorem split {e : W → I → E} {p : ℕ → I} {z : Scalar E 6}
    {y : End (width 5 k)} (r : Gives b w (count e p k z) y) :
    Q4ProductWalk.Count b (e w) (forest 6 k p) z (p ∘ nat) y.x y.line := by
  obtain ⟨s,t,h⟩ := asked r
  have walk := path h
  exact ⟨s,t,walk⟩

/--
id: F6887
from: [I0819, F6871, F6884, F6885]
keywords: [product tree price, fixed length, final projection]

This is the charge after any initial root split.
-/
theorem debit (n k : ℕ) : bill (script n k)=k*(2*n+k+1)+1 := by
  induction k generalizing n with
  | zero => simp [script,bill,draw]
  | succ k ih =>
    rw [script,Q4Program.add,Q4LayerFlow.debit,bill,ih]
    simp only [post]
    ring

end
end Akita.Q4ProductFlow
