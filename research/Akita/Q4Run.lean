import Akita.Q4Cube

/-! I0786. Ordinary sumcheck with an adaptive message at each step.
A transcript over the total tape includes values even on histories
that fail a subsequent check. -/
namespace Akita.Q4Run
open Q4Cube Q4Tape Q4Checks Suffix Finset EntryPrices RowCheck
noncomputable section

variable {Ω : Type*} {F : Type} [Field F] {n d : ℕ}
structure Packet (Ω : Type*) (F : Type) [Field F] (d : ℕ) where
  coin : Draw Ω F
  a : Ω → F
  b : Ω → F
  c : Ω → F
  oldA : Fixed coin a
  oldB : Fixed coin b
  oldC : Fixed coin c
  mode : ∀ w, d=2 ∧ c w=0 ∨ d=3

def newGoal (m : Packet Ω F d) (g : Ω → F) (w : Ω) :=
  FirstFault.message (g w) (m.a w) (m.b w) (m.c w) (m.coin.get w)
def rest (x : Draw Ω F) (f : Ω → Fn F (n+1)) (w : Ω) := fix (f w) (x.get w)
def push (x : Draw Ω F) (v : Ω → V F n) (w : Ω) : V F (n+1) := Fin.cons (x.get w) (v w)

inductive Run (d : ℕ) : {n : ℕ} → (Ω → Fn F n) → (Ω → F) →
    (Ω → V F n) → (Ω → F) → Prop
  | done (f : Ω → Fn F 0) (g : Ω → F) (x : Ω → V F 0) : Run d f g x g
  | more {k : ℕ} {f : Ω → Fn F (k+1)} {g : Ω → F} {x : Ω → V F k} {t : Ω → F}
      (m : Packet Ω F d) (data : Fixed m.coin f) (goal : Fixed m.coin g)
      (tail : Run d (rest m.coin f) (newGoal m g) x t) :
      Run d f g (push m.coin x) t

/--
id: F5953
from: [I0786, F5950, F5952, F5898]
keywords: [sumcheck, operand, omitted slope, prefix, actual messages]

At any fixed exterior, sum the true restricted operands first.
The resulting polynomial has both true endpoints. The only
coefficients supplied by the author are the wire messages.
-/
theorem localRound {f : Ω → Fn F (n+1)} {g : Ω → F}
    (m : Packet Ω F d) (data : Fixed m.coin f) (goal : Fixed m.coin g)
    (deg : ∀ w, Low d (n+1) (f w)) :
    Round F d (fun w => newGoal m g w=total (rest m.coin f w))
      (fun w => g w=total (f w)) := by
  refine ⟨m.coin,fun w => ?_⟩
  obtain ⟨p,h,e⟩ := slice (deg w) (fun _ => 1)
  have truth (a : F) : p.eval a=total (fix (f w) a) := by simpa [total] using e a
  refine ⟨g w,m.a w,m.b w,m.c w,p,h,m.mode w,fun a => ⟨?_,?_⟩⟩
  · intro ok
    rw [newGoal,goal,m.oldA,m.oldB,m.oldC,m.coin.read,rest,data,m.coin.read] at ok
    exact ok.trans (truth a).symm
  · intro ok
    rw [goal,data,endpoints,← truth,← truth,ok]

variable [Fintype F] [DecidableEq F] [Fintype Ω]

/--
id: F5954
from: [I0786, F5893, F5895, F5898, F5899, F5953]
keywords: [ordinary sumcheck, arbitrary depth, true polynomial, verifier update]

For an adaptive wire run the genuine terminal evaluation certifies
the original Boolean sum. No round polynomial is supplied as a premise.
-/
theorem Run.cost {f : Ω → Fn F n} {g t : Ω → F} {x : Ω → V F n}
    (r : Run d f g x t) (degree : ∀ w, Low d n (f w)) :
    Cost (Q F) (n*d) (fun w => t w=f w (x w)) (fun w => g w=total (f w)) := by
  induction r with
  | done f g x =>
    rw [zero_mul]
    refine sure fun w e => ?_
    rw [total,Fintype.sum_unique]
    exact e.trans (congrArg (f w) (Subsingleton.elim _ _))
  | @more k f g x t m data goal tail ih =>
    rw [Nat.succ_mul]
    have h (w : Ω) : Low d k (rest m.coin f w) := by
      have dw := degree w
      rw [Low] at dw
      exact dw.2 _
    exact (ih h).chain (localRound m data goal degree).test.cost

/--
id: F5955
from: [I0786, F5949, F5954]
keywords: [product sumcheck, separate operands, true openings, common point]

The two values are multiplied at the same fresh terminal point.
No independence between the two tables is needed.
-/
theorem inner (a b : Ω → Row n → F) (g t : Ω → F) (x : Ω → V F n)
    (r : Run 2 (fun w v => project (a w) v * project (b w) v) g x t) :
    Cost (Q F) (n*2)
      (fun w => t w=project (a w) (x w) * project (b w) (x w))
      (fun w => g w=∑ i, a w i*b w i) := by
  have h := r.cost fun w => (Q4Cube.dot (a w) (b w)).1
  exact h.map fun w u v => ⟨u,fun eq => v (eq.trans (Q4Cube.dot (a w) (b w)).2)⟩

/--
id: F5956
from: [I0786, F5955, O0418]
keywords: [signed opening, trace, transpose, thirty rounds, adaptive coefficients]

This is the terminal signed trace check. The opening supplies
the scalar at the final point and the reader reconstructs the
coefficient there. Every earlier draw may influence the weights.
-/
theorem signed (coef raw : Ω → Row 30 → F) (g t val atPoint : Ω → F)
    (x : Ω → V F 30)
    (r : Run 2 (fun w v => project (coef w) v * project (raw w) v) g x t) :
    Cost (Q F) 60 (fun w => t w=atPoint w*val w ∧
      atPoint w=project (coef w) (x w) ∧ val w=project (raw w) (x w))
      (fun w => g w=∑ i, coef w i*raw w i) := by
  apply (inner coef raw g t x r).map
  exact fun w h z => ⟨by rw [h.1,h.2.1,h.2.2],z⟩

end
end Akita.Q4Run
