import Akita.Q4Run

/-! I0786. Lift a deferred summand through the actual packets.
The challenge can vanish in any position. -/
namespace Akita.Q4Carry
open Polynomial Q4Run Q4Cube Q4Tape Q4Checks Finset Suffix
noncomputable section
variable {Ω : Type*} {F : Type} [Field F] {d n : ℕ}

def theta (x : V F n) := ∏ i, x i
def next (x : Draw Ω F) (k : Ω → F) := fun w => x.get w * k w
def shifted (g k : Ω → F) := fun w => g w+k w
def carry (t k : Ω → F) (x : Ω → V F n) := fun w => t w+theta (x w)*k w

inductive Deferred (d : ℕ) : {n : ℕ} → (Ω → Fn F n) → (Ω → F) →
    (Ω → F) → (Ω → V F n) → (Ω → F) → Prop
  | done (f : Ω → Fn F 0) (g k : Ω → F) (x : Ω → V F 0) : Deferred d f g k x g
  | more {j : ℕ} {f : Ω → Fn F (j+1)} {g k : Ω → F} {x : Ω → V F j} {t : Ω → F}
      (m : Packet Ω F d) (data : Fixed m.coin f) (goal : Fixed m.coin g)
      (pending : Fixed m.coin k)
      (tail : Deferred d (rest m.coin f) (newGoal m g) (next m.coin k) x t) :
      Deferred d f g k (push m.coin x) t

/--
id: F5957
from: [I0786, F4391, F5953]
keywords: [pending sum, packet transcript, adaptive sumcheck, zero corner]

Starting the same recursively chosen packets with a pending sum
adds the product of the low coordinates times that sum at the end.
The property follows from the omitted coefficient alone.
-/
theorem simulate {f : Ω → Fn F n} {g k t : Ω → F} {x : Ω → V F n}
    (run : Deferred d f g k x t) : Run d f (shifted g k) x (carry t k x) := by
  induction run with
  | done f g k x =>
    have e : carry g k x=shifted g k := by funext w; simp [carry,theta,shifted]
    rw [e]
    exact .done _ _ _
  | @more j f g k x t m data goal pending tail ih =>
    have update : shifted (newGoal m g) (next m.coin k)=newGoal m (shifted g k) := by
      funext w
      unfold shifted newGoal next FirstFault.message
      ring
    have endpt : carry t (next m.coin k) x=carry t k (push m.coin x) := by
      funext w
      simp only [carry,next,push,theta,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ]
      ring
    rw [update,endpt] at ih
    exact .more m data (fun w a => by rw [shifted,goal,pending]; rfl) ih

variable [Fintype F] [DecidableEq F] [Fintype Ω]

/--
id: F5958
from: [I0786, F5954, F5957]
keywords: [deferred scalar, sumcheck, exact folding, adaptive terminal]

An honest terminal equality for the lifted quantity recovers the
sum before deferral. Vanishing coordinates are charged by the
ordinary sumcheck proof itself.
-/
theorem Deferred.cost {f : Ω → Fn F n} {g k t : Ω → F} {x : Ω → V F n}
    (run : Deferred d f g k x t) (deg : ∀ w, Low d n (f w)) :
    Cost (Q F) (n*d) (fun w => t w+theta (x w)*k w=f w (x w))
      (fun w => g w+k w=total (f w)) :=
  (simulate run).cost deg

/--
id: F5959
from: [I0786, F5899]
keywords: [scalar multiplier, fixed components, affine discrepancy, arbitrary earlier messages]

An independent scalar separates both sides of two combined claims.
Neither incoming difference is permitted to depend on this scalar.
-/
theorem affine (y : Draw Ω F) (a b c e : Ω → F) (ba : Fixed y a) (bb : Fixed y b)
    (bc : Fixed y c) (be : Fixed y e) :
    Cost (Q F) 1 (fun w => a w+y.get w*b w=c w+y.get w*e w)
      (fun w => a w=c w ∧ b w=e w) := by
  apply Test.cost (F:=F)
  refine ⟨y,fun w => ?_⟩
  let p : F[X] := C (a w-c w)+X*C (b w-e w)
  refine ⟨p,by unfold p; compute_degree!,fun z => ⟨?_,?_⟩⟩
  · intro eq
    rw [ba,bb,bc,be,y.read] at eq
    simp only [p,eval_add,eval_C,eval_X,eval_mul]
    linear_combination eq
  intro eq
  have u := congrArg (fun t : F[X] => t.eval 0) eq
  have v := congrArg (fun t : F[X] => t.eval 1) eq
  simp [p] at u v
  rw [ba,bb,bc,be]
  exact ⟨sub_eq_zero.mp u,by linear_combination v-u⟩

end
end Akita.Q4Carry
